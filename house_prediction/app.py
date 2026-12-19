import os
import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv

# Always load this project's own .env file.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from datetime import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, abort
# pyrefly: ignore [missing-import]
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import joblib

# MongoDB PyMongo imports
# pyrefly: ignore [missing-import]
import pymongo
# pyrefly: ignore [missing-import]
from bson.objectid import ObjectId

# ============================================================
# FLASK APP SETUP & CONFIGURATION
# ============================================================

app = Flask(__name__)
secret_key = os.getenv("SECRET_KEY")
if not secret_key and os.getenv("FLASK_ENV") == "production":
    raise RuntimeError("SECRET_KEY must be configured in production.")
app.config.update(SECRET_KEY=secret_key or "dev-only-change-me",
    SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true")

# Flask-Login Setup
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message_category = "info"


# ============================================================
# LOCAL MONGODB CONFIGURATION (NO ATLAS / NO SQLITE)
# ============================================================

MONGO_URI = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "house_price_db")
ADMIN_EMAILS = {
    email.strip().lower()
    for email in os.getenv("ADMIN_EMAILS", "admin@housepriceai.com").split(",")
    if email.strip()
}

try:
    mongo_client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    mongo_client.admin.command("ping")
    mongo_db = mongo_client[MONGO_DB_NAME]

    # Enforce one account per email address.
    mongo_db.users.create_index("email", unique=True)
    mongo_db.prediction_history.create_index([("user_id", 1), ("created_at", -1)])
    mongo_db.favourites.create_index([("user_id", 1), ("prediction_id", 1)], unique=True)
    DB_TYPE = "mongodb"
    print(f"Connected to LOCAL MongoDB successfully: {MONGO_DB_NAME}")
except Exception as exc:
    raise RuntimeError(
        "Could not connect to local MongoDB. Make sure MongoDB Community Server "
        "is installed and its Windows service is running. Connection: " + MONGO_URI
    ) from exc


@app.context_processor
def inject_db_status():
    is_admin = bool(
        current_user.is_authenticated
        and getattr(current_user, "email", "").strip().lower() in ADMIN_EMAILS
    )
    return {
        "active_db_type": DB_TYPE,
        "active_db_name": "Local MongoDB Community Server",
        "is_admin": is_admin
    }


def is_current_user_admin():
    return bool(
        current_user.is_authenticated
        and getattr(current_user, "email", "").strip().lower() in ADMIN_EMAILS
    )


# ============================================================
# MONGODB DATA ACCESS LAYER
# ============================================================

def db_find_user_by_email(email):
    email_clean = email.strip().lower()
    doc = mongo_db.users.find_one({"email": email_clean})
    if not doc:
        return None
    return {
        "id": str(doc["_id"]),
        "full_name": doc.get("full_name", ""),
        "email": doc.get("email", ""),
        "password_hash": doc.get("password_hash", ""),
        "phone": doc.get("phone", ""),
        "address": doc.get("address", ""),
        "role": doc.get("role", "admin" if doc.get("email", "").strip().lower() in ADMIN_EMAILS else "user")  # Default to 'user' role
    }

def db_find_user_by_id(user_id):
    try:
        doc = mongo_db.users.find_one({"_id": ObjectId(user_id)})
    except Exception:
        return None
    if not doc:
        return None
    return {
        "id": str(doc["_id"]),
        "full_name": doc.get("full_name", ""),
        "email": doc.get("email", ""),
        "password_hash": doc.get("password_hash", ""),
        "phone": doc.get("phone", ""),
        "address": doc.get("address", ""),
        "role": doc.get("role", "admin" if doc.get("email", "").strip().lower() in ADMIN_EMAILS else "user")  # Default to 'user' role
    }

def db_create_user(full_name, email, password_hash, phone, address):
    user_doc = {
        "full_name": full_name,
        "email": email.strip().lower(),
        "password_hash": password_hash,
        "phone": phone,
        "address": address,
        "role": "admin" if email.strip().lower() in ADMIN_EMAILS else "user",
        "created_at": datetime.utcnow()
    }
    result = mongo_db.users.insert_one(user_doc)
    return str(result.inserted_id)

def db_save_prediction(user_id, pred_data):
    record = {
        "user_id": str(user_id),
        "area_sqft": pred_data["area_sqft"],
        "bedrooms": pred_data["bedrooms"],
        "bathrooms": pred_data["bathrooms"],
        "location": pred_data["location"],
        "property_type": pred_data["property_type"],
        "age_years": pred_data["age_years"],
        "floors": pred_data["floors"],
        "parking": pred_data["parking"],
        "balcony": pred_data["balcony"],
        "furnished_status": pred_data["furnished_status"],
        "property_facing": pred_data["property_facing"],
        "distance_to_city_km": pred_data["distance_to_city_km"],
        "nearby_schools": pred_data["nearby_schools"],
        "nearby_hospitals": pred_data["nearby_hospitals"],
        "predicted_price_lakhs": pred_data["predicted_price_lakhs"],
        "price_per_sqft": pred_data["price_per_sqft"],
        "created_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    }
    mongo_db.prediction_history.insert_one(record)

def db_get_user_predictions(user_id):
    docs = mongo_db.prediction_history.find({"user_id": str(user_id)}).sort("created_at", -1)
    results = []
    for doc in docs:
        doc["id"] = str(doc.pop("_id"))
        results.append(doc)
    return results

def db_list_all_users():
    """Admin function to list all users in the system."""
    docs = mongo_db.users.find().sort("email", 1)
    results = []
    for doc in docs:
        doc["id"] = str(doc.pop("_id"))
        results.append(doc)
    return results


# ============================================================
# USER MODEL & FLASK-LOGIN LOADER
# ============================================================

class User(UserMixin):
    def __init__(self, id, full_name, email, phone, address, role):
        self.id = str(id)
        self.full_name = full_name
        self.email = email
        self.phone = phone
        self.address = address
        self.role = role

@login_manager.user_loader
def load_user(user_id):
    u = db_find_user_by_id(user_id)
    if u:
        return User(
            id=u["id"],
            full_name=u["full_name"],
            email=u["email"],
            phone=u["phone"],
            address=u["address"],
            role=u["role"]
        )
    return None


# ============================================================
# LOAD MACHINE LEARNING MODEL & FEATURE IMPORTANCE
# ============================================================

MODEL_PATH = os.path.join(app.root_path, "models", "house_price_model.pkl")
model = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("House Price Prediction Model Loaded Successfully")
else:
    print("WARNING: Model file not found at", MODEL_PATH)

feature_importance_path = os.path.join(app.root_path, "dataset", "feature_importance.csv")
top_features = []
if os.path.exists(feature_importance_path):
    df_fi = pd.read_csv(feature_importance_path)
    top_features = df_fi.head(6).to_dict(orient="records")



# ============================================================
# LOCATION QUALITY SCORE HELPER
# ============================================================

def calculate_location_quality_score(data):
    """
    Calculate a Location Quality Score from 0 to 100.

    This is a separate location-quality index; it is NOT the
    machine-learning house-price prediction.

    Factors:
      - City/location baseline: 40%
      - Distance from city center: 25%
      - Nearby schools: 17.5%
      - Nearby hospitals: 17.5%
    """

    city_scores = {
        "Mumbai": 95,
        "Bangalore": 92,
        "Delhi": 90,
        "Pune": 88,
        "Hyderabad": 87,
        "Chennai": 86,
        "Kochi": 82,
        "Kolkata": 80,
        "Ahmedabad": 81
    }

    location_score = city_scores.get(
        str(data.get("location", "")).strip(),
        75
    )

    distance = float(data["distance_to_city_km"])

    if distance <= 2:
        distance_score = 100
    elif distance <= 5:
        distance_score = 90
    elif distance <= 10:
        distance_score = 75
    elif distance <= 15:
        distance_score = 60
    elif distance <= 25:
        distance_score = 40
    else:
        distance_score = 20

    schools = int(data["nearby_schools"])
    school_score = min((schools / 10) * 100, 100)

    hospitals = int(data["nearby_hospitals"])
    hospital_score = min((hospitals / 10) * 100, 100)

    final_score = (
        location_score * 0.40
        + distance_score * 0.25
        + school_score * 0.175
        + hospital_score * 0.175
    )

    return round(max(0, min(final_score, 100)))

# ============================================================
# ML PREDICTION HELPER
# ============================================================

def validate_prediction_input(data):
    """Reject non-finite, negative, implausible and malformed valuation inputs."""
    limits = {"area_sqft": (1,100000), "bedrooms": (1,30), "bathrooms": (1,30),
      "age_years": (0,200), "floors": (1,200), "parking": (0,100), "balcony": (0,30),
      "distance_to_city_km": (0,500), "nearby_schools": (0,100), "nearby_hospitals": (0,100)}
    for key, (low, high) in limits.items():
        try: value = float(data[key])
        except (KeyError, TypeError, ValueError): raise ValueError("Invalid numeric input: " + key)
        if not __import__("math").isfinite(value) or value < low or value > high:
            raise ValueError("Input out of allowed range: " + key)
    choices = {"location":{"Mumbai","Bangalore","Delhi","Pune","Hyderabad","Chennai","Kochi","Kolkata","Ahmedabad","Jaipur"},
      "property_type":{"Apartment","Villa","Independent House"},
      "furnished_status":{"Furnished","Unfurnished","Semi-Furnished"},
      "property_facing":{"North","South","East","West"}}
    for key, allowed in choices.items():
        if str(data.get(key,"")).strip() not in allowed: raise ValueError("Invalid selection: " + key)


def make_prediction(data):
    validate_prediction_input(data)
    if model is None:
        raise ValueError("Machine Learning Model is not loaded.")

    input_df = pd.DataFrame([{
        "area_sqft": float(data["area_sqft"]),
        "bedrooms": int(data["bedrooms"]),
        "bathrooms": int(data["bathrooms"]),
        "age_years": int(data["age_years"]),
        "floors": int(data["floors"]),
        "parking": int(data["parking"]),
        "balcony": int(data["balcony"]),
        "distance_to_city_km": float(data["distance_to_city_km"]),
        "nearby_schools": int(data["nearby_schools"]),
        "nearby_hospitals": int(data["nearby_hospitals"]),
        "location": data["location"],
        "property_type": data["property_type"],
        "furnished_status": data["furnished_status"],
        "property_facing": data["property_facing"]
    }])

    pred = model.predict(input_df)[0]
    return round(float(pred), 2)


# ============================================================
# AUTHENTICATION ROUTES (REGISTER, LOGIN, LOGOUT)
# ============================================================

@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("home"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        phone = request.form.get("phone", "").strip()
        address = request.form.get("address", "").strip()

        # Input Validation
        if not full_name or not email or not password or not phone or not address:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("register.html")

        # Check duplicate email
        existing_user = db_find_user_by_email(email)
        if existing_user:
            flash("An account with this email address already exists. Please login.", "warning")
            return render_template("register.html")

        # Hash password & insert
        pwd_hash = generate_password_hash(password)
        db_create_user(full_name, email, pwd_hash, phone, address)

        flash("Registration successful! Please login to your account.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("home"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        remember = True if request.form.get("remember") else False

        user_data = db_find_user_by_email(email)

        if not user_data or not check_password_hash(user_data["password_hash"], password):
            flash("Invalid email address or password.", "danger")
            return render_template("login.html")

        user_obj = User(
            id=user_data["id"],
            full_name=user_data["full_name"],
            email=user_data["email"],
            phone=user_data["phone"],
            address=user_data["address"],
            role=user_data["role"]
        )
        login_user(user_obj, remember=remember)
        flash(f"Welcome back, {user_obj.full_name}!", "success")

        next_page = request.args.get("next", "")
        if next_page.startswith("/") and not next_page.startswith("//"):
            return redirect(next_page)
        return redirect(url_for("home"))

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out successfully.", "info")
    return redirect(url_for("home"))


# ============================================================
# CORE APP ROUTES (HOME, PREDICT, HISTORY, ABOUT, SUPPORT)
# ============================================================

@app.route("/")
def home():
    return render_template(
        "index.html",
        top_features=top_features,
        prediction=None,
        prediction_crores=None,
        price_per_sqft=None,
        location_quality_score=None,
        input_data=None,
        error=None,
        db_type=DB_TYPE
    )


@app.route("/prediction")
@login_required
def prediction_page():
    return render_template(
        "prediction.html",
        prediction=None,
        prediction_crores=None,
        price_per_sqft=None,
        location_quality_score=None,
        input_data=None,
        error=None,
        db_type=DB_TYPE
    )


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        data = {
            "area_sqft": float(request.form["area_sqft"]),
            "bedrooms": int(request.form["bedrooms"]),
            "bathrooms": int(request.form["bathrooms"]),
            "age_years": int(request.form["age_years"]),
            "floors": int(request.form["floors"]),
            "parking": int(request.form["parking"]),
            "balcony": int(request.form["balcony"]),
            "distance_to_city_km": float(request.form["distance_to_city_km"]),
            "nearby_schools": int(request.form["nearby_schools"]),
            "nearby_hospitals": int(request.form["nearby_hospitals"]),
            "location": request.form["location"],
            "property_type": request.form["property_type"],
            "furnished_status": request.form["furnished_status"],
            "property_facing": request.form["property_facing"]
        }

        # Validations
        if data["area_sqft"] <= 0:
            return render_template("index.html", top_features=top_features, error="Area must be greater than 0 sq.ft.", db_type=DB_TYPE)
        if data["bedrooms"] < 1:
            return render_template("index.html", top_features=top_features, error="Bedrooms must be at least 1.", db_type=DB_TYPE)

        predicted_lakhs = make_prediction(data)
        location_quality_score = calculate_location_quality_score(data)
        predicted_crores = round(predicted_lakhs / 100, 2)
        price_per_sqft = round((predicted_lakhs * 100000) / data["area_sqft"], 2)

        # Automatically save prediction into database history for logged-in users
        if current_user.is_authenticated:
            try:
                pred_record = {
                    **data,
                    "predicted_price_lakhs": predicted_lakhs,
                    "price_per_sqft": price_per_sqft
                }
                db_save_prediction(current_user.id, pred_record)
            except Exception as e:
                print(f"Prediction history auto-save notice: {e}")

        referrer = request.referrer or ""
        template_name = "prediction.html" if "prediction" in referrer else "index.html"

        return render_template(
            template_name,
            top_features=top_features,
            prediction=predicted_lakhs,
            prediction_crores=predicted_crores,
            price_per_sqft=price_per_sqft,
            location_quality_score=location_quality_score,
            input_data=data,
            error=None,
            db_type=DB_TYPE
        )

    except ValueError:
        return render_template("index.html", top_features=top_features, error="Please fill all numeric fields with valid positive numbers.", db_type=DB_TYPE)
    except Exception as e:
        return render_template("index.html", top_features=top_features, error=f"Valuation error: {str(e)}", db_type=DB_TYPE)


@app.route("/save-prediction", methods=["POST"])
@login_required
def save_prediction_route():
    try:
        pred_data = {
            "area_sqft": float(request.form["area_sqft"]),
            "bedrooms": int(request.form["bedrooms"]),
            "bathrooms": int(request.form["bathrooms"]),
            "location": request.form["location"],
            "property_type": request.form["property_type"],
            "age_years": int(request.form["age_years"]),
            "floors": int(request.form["floors"]),
            "parking": int(request.form["parking"]),
            "balcony": int(request.form["balcony"]),
            "furnished_status": request.form["furnished_status"],
            "property_facing": request.form["property_facing"],
            "distance_to_city_km": float(request.form["distance_to_city_km"]),
            "nearby_schools": int(request.form["nearby_schools"]),
            "nearby_hospitals": int(request.form["nearby_hospitals"]),
            "predicted_price_lakhs": float(request.form["predicted_price_lakhs"]),
            "price_per_sqft": float(request.form["price_per_sqft"])
        }

        db_save_prediction(current_user.id, pred_data)
        flash("Valuation prediction saved successfully to your History!", "success")
        return redirect(url_for("history"))
    except Exception as e:
        flash(f"Could not save prediction: {str(e)}", "danger")
        return redirect(url_for("home"))


@app.route("/history")
@login_required
def history():
    predictions = db_get_user_predictions(current_user.id)
    return render_template("history.html", predictions=predictions, db_type=DB_TYPE)


@app.route("/about")
def about():
    return render_template("about.html", db_type=DB_TYPE)


@app.route("/customer-care", methods=["GET", "POST"])
def customer_care():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        subject = request.form.get("subject")

        flash(f"Thank you {name}! Your inquiry regarding '{subject}' has been submitted. We will contact you at {email} soon.", "success")
        return redirect(url_for("customer_care"))

    return render_template("customer_care.html", db_type=DB_TYPE)


# ============================================================
# AI CHATBOT ASSISTANT API
# ============================================================

@app.route("/api/chat", methods=["POST"])
def api_chat():
    try:
        req_data = request.get_json() or {}
        user_query = req_data.get("question", "").lower().strip()

        if not user_query:
            return jsonify({"response": "Please type a valid question."}), 400

        if "calculate" in user_query or "how" in user_query and "price" in user_query:
            reply = "House price is estimated by evaluating key property inputs (Carpet Area, Bedrooms, Bathrooms, Age, Location, Furnishing, Facing) using our trained <strong>Random Forest Regression model</strong>. It balances linear square footage with location demand multipliers."
        elif "regression" in user_query:
            reply = "<strong>Regression</strong> is a supervised Machine Learning technique used to predict continuous numerical values (such as house prices in Lakhs) based on input feature relationships. Our model uses 300 Decision Trees to minimize prediction errors."
        elif "sqft" in user_query or "square foot" in user_query or "sq.ft" in user_query:
            reply = "<strong>Price per Sq. Ft.</strong> is computed as: <code>Total Estimated Price (in ₹) / Total Area (in sq.ft)</code>. It allows homebuyers and investors to easily compare valuation efficiency across different property sizes."
        elif "lakh" in user_query or "crore" in user_query or "difference" in user_query:
            reply = "In the Indian monetary system:<br>• <strong>1 Lakh (₹)</strong> = ₹1,00,000 (100 Thousand)<br>• <strong>1 Crore (₹)</strong> = ₹1,00,00,000 (100 Lakhs / 10 Million).<br>Example: ₹52.40 Lakhs = 0.52 Crores."
        elif "feature" in user_query or "affect" in user_query or "factor" in user_query:
            reply = "The top factors influencing house valuations are:<br>1. <strong>Area (Sq.Ft)</strong><br>2. <strong>City Location</strong> (Metros command higher rates per sq.ft)<br>3. <strong>Number of Bedrooms & Bathrooms</strong><br>4. <strong>Distance to City Center</strong><br>5. <strong>Property Age & Furnishing Status</strong>."
        elif "enter" in user_query or "information" in user_query or "how to use" in user_query:
            reply = "To get a valuation: Go to the <strong>Predict Price</strong> page or Dashboard form, select your city, enter carpet area in sq.ft, choose bedroom/bathroom counts, and click <strong>Predict House Price</strong>."
        elif "mean" in user_query or "prediction" in user_query:
            reply = "The prediction represents an estimated market value in Indian Lakhs (₹) generated by analyzing similar real estate sales records in the dataset. It provides a data-driven benchmark for buyers and sellers."
        else:
            reply = "I am trained to help with real estate valuation metrics, regression algorithms, price per sq.ft calculations, and input guidelines! Try asking: <em>'How is house price calculated?'</em> or <em>'What is regression?'</em>"

        return jsonify({"response": reply})
    except Exception as e:
        return jsonify({"response": f"Error answering question: {str(e)}"}), 500


# ============================================================
# JSON PREDICTION API
# ============================================================

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "error": "No JSON payload provided"}), 400

        required_fields = [
            "area_sqft", "bedrooms", "bathrooms", "age_years", "floors",
            "parking", "balcony", "distance_to_city_km", "nearby_schools",
            "nearby_hospitals", "location", "property_type", "furnished_status", "property_facing"
        ]

        missing = [f for f in required_fields if f not in data]
        if missing:
            return jsonify({"success": False, "error": "Missing fields", "missing": missing}), 400

        pred_lakhs = make_prediction(data)
        location_quality_score = calculate_location_quality_score(data)

        return jsonify({
            "success": True,
            "predicted_price_lakhs": pred_lakhs,
            "predicted_price_crores": round(pred_lakhs / 100, 2),
            "price_per_sqft": round((pred_lakhs * 100000) / float(data["area_sqft"]), 2),
            "location_quality_score": location_quality_score,
            "currency": "INR"
        })

    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception:
        app.logger.exception("Prediction API failed")
        return jsonify({"success": False, "error": "Prediction service temporarily unavailable"}), 500


# ============================================================
# MONGODB TABLES VIEW ROUTE
# ============================================================

@app.route("/mongo-tables")
@login_required
def mongo_tables():
    """Display all MongoDB collections as SQL-style HTML tables."""
    if not is_current_user_admin():
        abort(403)

    user_rows = []
    for doc in mongo_db.users.find().sort("created_at", -1):
        email = doc.get("email", "")
        user_rows.append({
            "_id": str(doc["_id"]),
            "full_name": doc.get("full_name", ""),
            "email": email,
            "phone": doc.get("phone", ""),
            "address": doc.get("address", ""),
            "role": doc.get("role", "admin" if email.lower() in ADMIN_EMAILS else "user"),
            "created_at": doc.get("created_at", "")
        })

    prediction_rows = []
    for doc in mongo_db.prediction_history.find().sort("created_at", -1):
        row = dict(doc)
        row["_id"] = str(row.pop("_id"))
        prediction_rows.append(row)

    return render_template(
        "mongo_tables.html",
        user_rows=user_rows,
        prediction_rows=prediction_rows,
        db_type=DB_TYPE
    )


# ============================================================
# ADMIN ROUTES
# ============================================================

@app.route("/admin/users")
@login_required
def admin_users():
    if not is_current_user_admin():
        abort(403)

    users = []
    for doc in mongo_db.users.find().sort("created_at", -1):
        email = doc.get("email", "")
        user_id = str(doc["_id"])
        users.append({
            "id": user_id,
            "full_name": doc.get("full_name", ""),
            "email": email,
            "phone": doc.get("phone", ""),
            "address": doc.get("address", ""),
            "role": doc.get("role", "admin" if email.lower() in ADMIN_EMAILS else "user"),
            "created_at": doc.get("created_at", ""),
            "prediction_count": mongo_db.prediction_history.count_documents({"user_id": user_id})
        })

    return render_template(
        "admin_users.html",
        users=users,
        db_type=DB_TYPE
    )


# ============================================================
# RUN SERVER
# ============================================================

from feature_suite import feature_bp
app.config["FEATURE_DB"] = mongo_db
app.register_blueprint(feature_bp)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")