"""Feature suite for the Home Price Prediction Flask application."""
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
import math
import os

import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request, send_file
from flask_login import current_user, login_required
from bson.objectid import ObjectId
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CITIES = {
    "Mumbai": (19.0760, 72.8777), "Bangalore": (12.9716, 77.5946),
    "Delhi": (28.6139, 77.2090), "Pune": (18.5204, 73.8567),
    "Hyderabad": (17.3850, 78.4867), "Chennai": (13.0827, 80.2707),
    "Kochi": (9.9312, 76.2673), "Kolkata": (22.5729, 88.3639),
    "Ahmedabad": (23.0225, 72.5714), "Jaipur": (26.9124, 75.7872)
}
NUMERIC = ["area_sqft", "bedrooms", "bathrooms", "age_years", "floors",
           "parking", "balcony", "distance_to_city_km", "nearby_schools", "nearby_hospitals"]
CATEGORICAL = ["location", "property_type", "furnished_status", "property_facing"]
FIELDS = NUMERIC + CATEGORICAL
_model_metrics_cache = None


@lru_cache(maxsize=1)
def _fallback_model(dataset_path):
    """Train a reproducible fallback when the optional joblib artifact is absent."""
    frame = pd.read_csv(dataset_path).dropna(subset=FIELDS + ["price_lakhs"])
    x = frame[FIELDS]
    y = pd.to_numeric(frame["price_lakhs"], errors="coerce")
    valid = y.notna()
    pre = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])
    pipeline = Pipeline([("preprocess", pre), ("model", ExtraTreesRegressor(
        n_estimators=180, min_samples_leaf=2, random_state=42, n_jobs=-1
    ))])
    pipeline.fit(x.loc[valid], y.loc[valid])
    return pipeline


def create_feature_blueprint(database, predictor):
    bp = Blueprint("features", __name__)

    def safe_predict(data):
        try:
            return predictor(data)
        except ValueError as exc:
            if "not loaded" not in str(exc).lower():
                raise
            path = os.path.join(current_app.root_path, "dataset", "cleaned_house_price.csv")
            if not os.path.exists(path):
                raise ValueError("Prediction model and training dataset are unavailable.") from exc
            row = {key: data[key] for key in FIELDS}
            return round(float(_fallback_model(path).predict(pd.DataFrame([row]))[0]), 2)

    def property_payload(doc):
        return {
            "id": str(doc["_id"]), "name": doc.get("name", "Saved property"),
            "location": doc.get("location", ""), "property_type": doc.get("property_type", ""),
            "area_sqft": doc.get("area_sqft", 0), "bedrooms": doc.get("bedrooms", 0),
            "predicted_price_lakhs": doc.get("predicted_price_lakhs", 0),
            "price_per_sqft": doc.get("price_per_sqft", 0),
            "favorite": bool(doc.get("favorite", False)),
            "created_at": doc.get("created_at", "")
        }

    @bp.route("/features")
    @login_required
    def feature_dashboard():
        return render_template("features.html")

    @bp.get("/api/features/dashboard")
    @login_required
    def dashboard_data():
        history = list(database.prediction_history.find({"user_id": str(current_user.id)}).sort("created_at", -1).limit(1000))
        values = [float(x.get("predicted_price_lakhs", 0) or 0) for x in history]
        saved = list(database.saved_properties.find({"user_id": str(current_user.id)}))
        return jsonify({
            "prediction_count": len(history),
            "average_lakhs": round(sum(values) / len(values), 2) if values else 0,
            "highest_lakhs": round(max(values), 2) if values else 0,
            "latest_lakhs": round(values[0], 2) if values else 0,
            "saved_count": len(saved),
            "favorite_count": sum(1 for x in saved if x.get("favorite")),
            "recent": [{"id": str(x["_id"]), "predicted_price_lakhs": x.get("predicted_price_lakhs", 0)} for x in history[:8]]
        })

    @bp.route("/api/features/properties", methods=["GET", "POST"])
    @login_required
    def properties():
        if request.method == "GET":
            return jsonify({"properties": [property_payload(x) for x in database.saved_properties.find({"user_id": str(current_user.id)}).sort("created_at", -1)]})
        data = request.get_json(silent=True) or {}
        missing = [key for key in FIELDS if key not in data]
        if missing:
            return jsonify({"error": "Missing property fields", "missing": missing}), 400
        try:
            clean = {}
            for key in NUMERIC:
                value = float(data[key])
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Numeric property values must be finite and non-negative.")
                clean[key] = int(value) if key in NUMERIC[1:] else value
            if clean["area_sqft"] <= 0 or clean["bedrooms"] < 1:
                raise ValueError("Area must be positive and bedrooms must be at least one.")
            for key in CATEGORICAL:
                clean[key] = str(data[key]).strip()
                if not clean[key] or len(clean[key]) > 80:
                    raise ValueError("Please provide valid categorical property details.")
            price = float(safe_predict(clean))
            clean.update({
                "name": str(data.get("name") or (clean["property_type"] + " in " + clean["location"]))[:100],
                "predicted_price_lakhs": price,
                "price_per_sqft": round(price * 100000 / clean["area_sqft"], 2),
                "user_id": str(current_user.id), "favorite": False,
                "created_at": datetime.now(timezone.utc)
            })
            result = database.saved_properties.insert_one(clean)
            clean["_id"] = result.inserted_id
            return jsonify({"property": property_payload(clean)}), 201
        except (TypeError, ValueError, KeyError) as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            current_app.logger.exception("Unable to save property")
            return jsonify({"error": "Could not save property. Please try again."}), 500

    @bp.post("/api/features/properties/<property_id>/favorite")
    @login_required
    def toggle_favorite(property_id):
        try:
            oid = ObjectId(property_id)
        except Exception:
            return jsonify({"error": "Invalid property id."}), 400
        doc = database.saved_properties.find_one({"_id": oid, "user_id": str(current_user.id)})
        if not doc:
            return jsonify({"error": "Property not found."}), 404
        value = not bool(doc.get("favorite", False))
        database.saved_properties.update_one({"_id": oid, "user_id": str(current_user.id)}, {"$set": {"favorite": value}})
        return jsonify({"favorite": value})

    @bp.post("/api/features/compare")
    @login_required
    def compare_properties():
        data = request.get_json(silent=True) or {}
        ids = data.get("ids", [])
        if not isinstance(ids, list) or not 2 <= len(ids) <= 4:
            return jsonify({"error": "Choose between two and four saved properties."}), 400
        try:
            object_ids = [ObjectId(x) for x in ids]
        except Exception:
            return jsonify({"error": "One or more property IDs are invalid."}), 400
        docs = list(database.saved_properties.find({"_id": {"$in": object_ids}, "user_id": str(current_user.id)}))
        if len(docs) != len(set(ids)):
            return jsonify({"error": "Some selected properties were not found."}), 404
        return jsonify({"properties": [property_payload(x) for x in docs]})

    @bp.get("/features/report/<property_id>.pdf")
    @login_required
    def valuation_report(property_id):
        try:
            doc = database.saved_properties.find_one({"_id": ObjectId(property_id), "user_id": str(current_user.id)})
        except Exception:
            doc = None
        if not doc:
            return jsonify({"error": "Saved property not found."}), 404
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.pdfgen import canvas
            buffer = BytesIO()
            pdf = canvas.Canvas(buffer, pagesize=A4)
            width, height = A4
            y = height - 64
            pdf.setTitle("Home Price AI - Property Valuation")
            pdf.setFont("Helvetica-Bold", 20)
            pdf.drawString(48, y, "Home Price AI | Valuation Report")
            y -= 34
            pdf.setFont("Helvetica", 10)
            pdf.drawString(48, y, "Prepared for: " + str(current_user.full_name)[:80])
            y -= 24
            pdf.setFont("Helvetica-Bold", 14)
            pdf.drawString(48, y, str(doc.get("name", "Saved property"))[:90])
            y -= 28
            rows = [
                ("Location", doc.get("location", "")), ("Property type", doc.get("property_type", "")),
                ("Area", str(doc.get("area_sqft", "")) + " sq.ft"),
                ("Bedrooms", str(doc.get("bedrooms", ""))), ("Bathrooms", str(doc.get("bathrooms", ""))),
                ("Estimated value", "INR " + format(float(doc.get("predicted_price_lakhs", 0)), ",.2f") + " lakhs"),
                ("Estimated price / sq.ft", "INR " + format(float(doc.get("price_per_sqft", 0)), ",.2f"))
            ]
            for label, value in rows:
                pdf.setFont("Helvetica-Bold", 10)
                pdf.drawString(48, y, label + ":")
                pdf.setFont("Helvetica", 10)
                pdf.drawString(190, y, str(value)[:85])
                y -= 22
            y -= 16
            pdf.setFont("Helvetica-Bold", 10)
            pdf.drawString(48, y, "Important")
            y -= 17
            pdf.setFont("Helvetica", 9)
            for line in ["This is an automated indicative estimate, not a certified appraisal or offer.",
                         "Actual transaction value depends on title, condition, locality, demand and inspection.",
                         "Investment outcomes are uncertain; verify market data independently."]:
                pdf.drawString(48, y, line)
                y -= 15
            pdf.save()
            buffer.seek(0)
            return send_file(buffer, mimetype="application/pdf", as_attachment=True,
                             download_name="property-valuation-" + property_id[:8] + ".pdf")
        except ImportError:
            return jsonify({"error": "PDF support is not installed. Install requirements.txt."}), 503

    @bp.post("/api/features/models/compare")
    @login_required
    def compare_models():
        global _model_metrics_cache
        if _model_metrics_cache is not None:
            return jsonify({"models": _model_metrics_cache, "note": "Metrics use a fixed held-out split; lower MAE/RMSE and higher R² are better."})
        path = os.path.join(current_app.root_path, "dataset", "cleaned_house_price.csv")
        if not os.path.exists(path):
            return jsonify({"error": "Training dataset is missing."}), 503
        try:
            frame = pd.read_csv(path).dropna(subset=FIELDS + ["price_lakhs"])
            x = frame[FIELDS]
            y = pd.to_numeric(frame["price_lakhs"], errors="coerce")
            valid = y.notna()
            x, y = x.loc[valid], y.loc[valid]
            if len(x) < 30:
                return jsonify({"error": "Not enough valid rows to compare models."}), 422
            x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
            scores = []
            candidates = [
                ("Random Forest", RandomForestRegressor(n_estimators=140, min_samples_leaf=2, random_state=42, n_jobs=-1)),
                ("Extra Trees", ExtraTreesRegressor(n_estimators=160, min_samples_leaf=2, random_state=42, n_jobs=-1)),
                ("Gradient Boosting", HistGradientBoostingRegressor(max_iter=140, learning_rate=0.08, random_state=42))
            ]
            for name, estimator in candidates:
                pre = ColumnTransformer([
                    ("numeric", StandardScaler(), NUMERIC),
                    ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)
                ])
                pipeline = Pipeline([("preprocess", pre), ("model", estimator)])
                pipeline.fit(x_train, y_train)
                pred = pipeline.predict(x_test)
                scores.append({"model": name, "mae_lakhs": round(float(mean_absolute_error(y_test, pred)), 3),
                               "rmse_lakhs": round(float(mean_squared_error(y_test, pred) ** 0.5), 3),
                               "r2": round(float(r2_score(y_test, pred)), 4)})
            _model_metrics_cache = sorted(scores, key=lambda row: row["mae_lakhs"])
            return jsonify({"models": _model_metrics_cache, "note": "Same 80/20 hold-out split and features for every model. Lower MAE/RMSE and higher R² are better."})
        except Exception:
            current_app.logger.exception("Model comparison failed")
            return jsonify({"error": "Model comparison could not be completed. Check dataset and ML dependencies."}), 500

    @bp.get("/api/features/map")
    @login_required
    def property_map_data():
        grouped = list(database.saved_properties.aggregate([
            {"$match": {"user_id": str(current_user.id)}},
            {"$group": {"_id": "$location", "count": {"$sum": 1},
                        "average_lakhs": {"$avg": "$predicted_price_lakhs"}}}
        ]))
        markers = []
        for item in grouped:
            city = item.get("_id", "")
            if city in CITIES:
                markers.append({"city": city, "lat": CITIES[city][0], "lng": CITIES[city][1],
                                "count": item["count"], "average_lakhs": round(item.get("average_lakhs", 0) or 0, 2)})
        return jsonify({"markers": markers, "precision": "City-centre markers are approximate, not property addresses."})

    @bp.post("/api/features/investment")
    @login_required
    def investment_calculator():
        data = request.get_json(silent=True) or {}
        try:
            purchase = float(data.get("purchase_price_lakhs", 0))
            rent = float(data.get("monthly_rent", 0))
            costs = float(data.get("annual_costs", 0))
            appreciation = float(data.get("annual_appreciation_percent", 0))
            years = int(data.get("holding_years", 5))
            if not all(math.isfinite(v) for v in (purchase, rent, costs, appreciation)):
                raise ValueError("Enter finite numeric values.")
            if purchase <= 0 or rent < 0 or costs < 0 or not 0 <= appreciation <= 50 or not 1 <= years <= 50:
                raise ValueError("Use positive purchase price, non-negative rent/costs, 0-50% appreciation and 1-50 years.")
            annual_rent_lakhs = rent * 12 / 100000
            net_income = annual_rent_lakhs - costs / 100000
            gross_yield = annual_rent_lakhs / purchase * 100
            net_yield = net_income / purchase * 100
            future_value = purchase * (1 + appreciation / 100) ** years
            total_gain = future_value - purchase + net_income * years
            return jsonify({"gross_yield_percent": round(gross_yield, 2), "net_yield_percent": round(net_yield, 2),
                            "future_value_lakhs": round(future_value, 2), "estimated_total_gain_lakhs": round(total_gain, 2),
                            "annual_net_rent_lakhs": round(net_income, 2),
                            "disclaimer": "Illustrative scenario only; excludes taxes, vacancy, financing, transaction costs and changing rent."})
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    return bp
