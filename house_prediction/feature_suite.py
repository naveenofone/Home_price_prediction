"""Optional feature suite for HomePrice AI. Keeps Flask + MongoDB as the application stack."""
from datetime import datetime, timezone
from io import BytesIO
from math import isfinite
from flask import Blueprint, current_app, render_template_string, request, abort, send_file, flash, redirect, url_for
from flask_login import login_required, current_user
from bson.objectid import ObjectId

feature_bp = Blueprint("features", __name__, url_prefix="/features")

CITIES = {
    "Mumbai": (19.0760, 72.8777), "Bangalore": (12.9716, 77.5946),
    "Delhi": (28.6139, 77.2090), "Pune": (18.5204, 73.8567),
    "Hyderabad": (17.3850, 78.4867), "Chennai": (13.0827, 80.2707),
    "Kochi": (9.9312, 76.2673), "Kolkata": (22.5726, 88.3639),
    "Ahmedabad": (23.0225, 72.5714), "Jaipur": (26.9124, 75.7873),
}

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ title }} | HomePrice AI</title><style>
:root{font-family:Inter,system-ui,sans-serif;color:#172033;background:#f4f7fb}body{margin:0}header{background:#14243a;color:white;padding:18px 5%;display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}a{color:#1769aa;text-decoration:none}header a{color:#fff;margin-right:14px}.wrap{max-width:1100px;margin:28px auto;padding:0 18px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}.card{background:white;border:1px solid #e1e8f0;border-radius:14px;padding:20px;box-shadow:0 5px 18px #1720330a}.metric{font-size:28px;font-weight:750;margin:8px 0}label{display:block;margin:10px 0 5px;font-weight:600}input,select{padding:10px;border:1px solid #cbd5e1;border-radius:8px;width:100%;box-sizing:border-box}button,.btn{display:inline-block;background:#1769aa;color:white;border:0;border-radius:8px;padding:10px 15px;cursor:pointer;margin-top:12px}table{width:100%;border-collapse:collapse;background:white}td,th{padding:11px;border-bottom:1px solid #e5eaf0;text-align:left}small,.muted{color:#64748b}.flash{padding:10px;background:#e8f5e9;margin-bottom:12px;border-radius:8px}#map{height:480px;border-radius:12px}.actions{display:flex;gap:10px;flex-wrap:wrap}h1{margin-top:0}</style>{% if map %}<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">{% endif %}</head><body><header><b>HomePrice AI · Property Intelligence</b><nav><a href="/features/">Dashboard</a><a href="/features/compare">Compare</a><a href="/features/favourites">Favourites</a><a href="/features/map">Map</a><a href="/features/investment">Investment</a><a href="/">Home</a></nav></header><main class="wrap">{% with messages=get_flashed_messages() %}{% for m in messages %}<div class="flash">{{m}}</div>{% endfor %}{% endwith %}{{ body|safe }}</main>{% if map %}<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>{% endif %}</body></html>"""

def page(title, body, **ctx):
    return render_template_string(PAGE, title=title, body=render_template_string(body, **ctx), map=ctx.get("map", False))

def _history():
    return list(current_app.config["FEATURE_DB"].prediction_history.find({"user_id": str(current_user.id)}).sort("created_at", -1).limit(100))

def _id(value):
    try:
        return ObjectId(value)
    except Exception:
        abort(404)

def _owned_prediction(value):
    doc = current_app.config["FEATURE_DB"].prediction_history.find_one({"_id": _id(value), "user_id": str(current_user.id)})
    if not doc:
        abort(404)
    return doc

@feature_bp.get("/")
@login_required
def dashboard():
    rows = _history()
    favs = current_app.config["FEATURE_DB"].favourites.count_documents({"user_id": str(current_user.id)})
    prices = [float(x.get("predicted_price_lakhs", 0) or 0) for x in rows]
    avg = sum(prices) / len(prices) if prices else 0
    body = """<h1>Advanced valuation dashboard</h1><p class="muted">Your personal property valuation activity and saved shortlist.</p><div class="grid"><section class="card"><small>Total valuations</small><div class="metric">{{n}}</div></section><section class="card"><small>Average estimated value</small><div class="metric">₹{{'%.2f'|format(avg)}} L</div></section><section class="card"><small>Favourite properties</small><div class="metric">{{favs}}</div></section></div><h2>Recent valuations</h2>{% if rows %}<table><tr><th>City</th><th>Area</th><th>Estimate</th><th>Date</th><th>Actions</th></tr>{% for p in rows %}<tr><td>{{p.location}}</td><td>{{p.area_sqft}} sqft</td><td>₹{{p.predicted_price_lakhs}} L</td><td>{{p.created_at}}</td><td><a href="{{url_for('features.report',prediction_id=p._id)}}">PDF</a> · <a href="{{url_for('features.toggle_favourite',prediction_id=p._id)}}">♥ Save</a></td></tr>{% endfor %}</table>{% else %}<p>No valuations yet. Run a prediction from the main app first.</p>{% endif %}<p class="actions"><a class="btn" href="{{url_for('features.compare')}}">Compare properties</a><a class="btn" href="{{url_for('features.models')}}">Compare ML models</a></p>"""
    return page("Dashboard", body, rows=rows, n=len(rows), avg=avg, favs=favs)

@feature_bp.get("/favourite/<prediction_id>")
@login_required
def toggle_favourite(prediction_id):
    p = _owned_prediction(prediction_id)
    db = current_app.config["FEATURE_DB"]
    query = {"user_id": str(current_user.id), "prediction_id": str(p["_id"])}
    if db.favourites.find_one(query):
        db.favourites.delete_one(query)
        flash("Removed from favourites.")
    else:
        db.favourites.update_one(query, {"$set": {**query, "created_at": datetime.now(timezone.utc)}}, upsert=True)
        flash("Added to favourites.")
    return redirect(request.referrer if request.referrer and request.referrer.startswith("/") else url_for("features.dashboard"))

@feature_bp.get("/favourites")
@login_required
def favourites():
    db = current_app.config["FEATURE_DB"]
    ids = [x["prediction_id"] for x in db.favourites.find({"user_id": str(current_user.id)})]
    rows = []
    for value in ids:
        try:
            doc = db.prediction_history.find_one({"_id": ObjectId(value), "user_id": str(current_user.id)})
            if doc: rows.append(doc)
        except Exception: pass
    body = """<h1>Saved properties & favourites</h1>{% if rows %}<table><tr><th>Location</th><th>Property</th><th>Estimate</th><th></th></tr>{% for p in rows %}<tr><td>{{p.location}}</td><td>{{p.area_sqft}} sqft · {{p.bedrooms}} BHK</td><td>₹{{p.predicted_price_lakhs}} L</td><td><a href="{{url_for('features.toggle_favourite',prediction_id=p._id)}}">Remove</a> · <a href="{{url_for('features.report',prediction_id=p._id)}}">PDF</a></td></tr>{% endfor %}</table>{% else %}<p>No favourites saved yet. Save a valuation from your dashboard.</p>{% endif %}"""
    return page("Favourites", body, rows=rows)

@feature_bp.route("/compare", methods=["GET", "POST"])
@login_required
def compare():
    rows = _history()
    selected = request.form.getlist("property_ids") if request.method == "POST" else []
    chosen = []
    for value in selected[:4]:
        chosen.append(_owned_prediction(value))
    body = """<h1>Property comparison</h1><p class="muted">Select up to four of your own valuation records. Estimates are model outputs, not verified asking or transaction prices.</p><form method="post"><div class="grid">{% for p in rows %}<label class="card"><input style="width:auto" type="checkbox" name="property_ids" value="{{p._id}}" {% if p._id|string in selected %}checked{% endif %}> {{p.location}} · {{p.area_sqft}} sqft · ₹{{p.predicted_price_lakhs}} L</label>{% endfor %}</div><button>Compare selected</button></form>{% if chosen %}<h2>Side-by-side comparison</h2><table><tr><th>Metric</th>{% for p in chosen %}<th>{{p.location}}</th>{% endfor %}</tr>{% for key,label in fields %}<tr><td>{{label}}</td>{% for p in chosen %}<td>{{p.get(key,'—')}}</td>{% endfor %}</tr>{% endfor %}</table>{% endif %}"""
    fields = [("area_sqft","Area (sqft)"),("bedrooms","Bedrooms"),("bathrooms","Bathrooms"),("property_type","Type"),("age_years","Age (years)"),("predicted_price_lakhs","Estimated value (₹ lakh)"),("price_per_sqft","₹ per sqft"),("location_quality_score","Location score (if available)")]
    return page("Compare", body, rows=rows, chosen=chosen, selected=selected, fields=fields)

@feature_bp.get("/report/<prediction_id>")
@login_required
def report(prediction_id):
    p = _owned_prediction(prediction_id)
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError:
        abort(503, "Install reportlab to enable PDF valuation reports.")
    stream = BytesIO()
    pdf = canvas.Canvas(stream, pagesize=A4)
    pdf.setTitle("HomePrice AI Valuation Report")
    pdf.setFont("Helvetica-Bold", 20); pdf.drawString(52, 790, "HomePrice AI")
    pdf.setFont("Helvetica", 11); pdf.drawString(52, 765, "Indicative property valuation report · INR")
    pdf.setFont("Helvetica-Bold", 16); pdf.drawString(52, 720, "Estimated value: Rs. %.2f lakh" % float(p.get("predicted_price_lakhs", 0)))
    pdf.setFont("Helvetica", 11)
    fields = [("Location",p.get("location","")),("Property type",p.get("property_type","")),("Area (sqft)",p.get("area_sqft","")),("Bedrooms",p.get("bedrooms","")),("Bathrooms",p.get("bathrooms","")),("Age (years)",p.get("age_years","")),("Price per sqft (INR)",p.get("price_per_sqft","")),("Valuation date",str(p.get("created_at","")))]
    y = 680
    for label, value in fields:
        pdf.drawString(60,y, "%s: %s" % (label, value)); y -= 25
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(52, 100, "Indicative automated estimate only; not a bank valuation, survey, legal opinion or guaranteed sale price.")
    pdf.drawString(52, 84, "Validate property title, condition, locality and current comparable transactions independently.")
    pdf.save(); stream.seek(0)
    return send_file(stream, mimetype="application/pdf", as_attachment=True, download_name="homeprice-valuation-%s.pdf" % str(p["_id"])[-8:])

@feature_bp.get("/models")
@login_required
def models():
    import os
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    path = os.path.join(current_app.root_path, "dataset", "cleaned_house_price.csv")
    if not os.path.exists(path):
        return page("Model comparison", "<h1>ML model comparison</h1><p>Dataset not found at dataset/cleaned_house_price.csv.</p>")
    data = pd.read_csv(path).dropna(subset=["price_lakhs"])
    y = pd.to_numeric(data.pop("price_lakhs"), errors="coerce")
    data = data.loc[y.notna()]; y = y.loc[y.notna()]
    numeric = data.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in data.columns if c not in numeric]
    transform = ColumnTransformer([("num", SimpleImputer(strategy="median"), numeric),("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical)])
    Xtr, Xte, ytr, yte = train_test_split(data, y, test_size=.2, random_state=42)
    estimators = [("Random Forest",RandomForestRegressor(n_estimators=120,min_samples_leaf=2,n_jobs=-1,random_state=42)),("Extra Trees",ExtraTreesRegressor(n_estimators=120,min_samples_leaf=2,n_jobs=-1,random_state=42)),("Gradient Boosting",GradientBoostingRegressor(random_state=42)),("Hist Gradient Boosting",HistGradientBoostingRegressor(random_state=42))]
    scores=[]
    for name, estimator in estimators:
        pipe=make_pipeline(transform, estimator)
        try:
            pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
            scores.append({"name":name,"mae":round(float(mean_absolute_error(yte,pred)),2),"rmse":round(float(mean_squared_error(yte,pred)**.5),2),"r2":round(float(r2_score(yte,pred)),4)})
        except Exception as exc:
            current_app.logger.exception("Model benchmark failed: %s", name)
    body = """<h1>Multiple ML model comparison</h1><p class="muted">Fresh 80/20 holdout benchmark on cleaned_house_price.csv (random_state=42). Lower MAE/RMSE and higher R² are better. This benchmark is not proof that the deployed pickle uses the same split or training pipeline.</p>{% if scores %}<table><tr><th>Model</th><th>MAE (₹ lakh)</th><th>RMSE (₹ lakh)</th><th>R²</th></tr>{% for s in scores %}<tr><td>{{s.name}}</td><td>{{s.mae}}</td><td>{{s.rmse}}</td><td>{{s.r2}}</td></tr>{% endfor %}</table>{% else %}<p>Could not train benchmark models; check server logs and scikit-learn version.</p>{% endif %}"""
    return page("Model comparison", body, scores=scores)

@feature_bp.get("/map")
@login_required
def property_map():
    rows = _history()
    points=[]
    for p in rows:
        coords=CITIES.get(p.get("location"))
        if coords: points.append({"lat":coords[0],"lng":coords[1],"city":p.get("location"),"price":p.get("predicted_price_lakhs"),"area":p.get("area_sqft")})
    body = """<h1>Interactive real estate map</h1><p class="muted">Markers show city-level locations from your saved valuations. They are city-centre approximations, not exact property addresses.</p><div id="map"></div><script>const map=L.map('map').setView([20.5937,78.9629],5);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:18,attribution:'&copy; OpenStreetMap'}).addTo(map);const pts={{points|tojson}};pts.forEach(p=>L.marker([p.lat,p.lng]).addTo(map).bindPopup('<b>'+p.city+'</b><br>Estimate: ₹'+p.price+' lakh<br>'+p.area+' sqft'));if(pts.length){map.fitBounds(pts.map(p=>[p.lat,p.lng]),{padding:[30,30]});}</script>"""
    return page("Property map", body, points=points, map=True)

@feature_bp.route("/investment", methods=["GET","POST"])
@login_required
def investment():
    result=None
    if request.method=="POST":
        try:
            price=float(request.form.get("purchase_price","0")); rent=float(request.form.get("monthly_rent","0"))
            costs=float(request.form.get("annual_costs","0")); growth=float(request.form.get("annual_appreciation","0"))
            years=int(request.form.get("years","5"))
            if not all(isfinite(x) for x in (price,rent,costs,growth)) or price<=0 or rent<0 or costs<0 or years<1 or years>40 or growth < -50 or growth > 100: raise ValueError
            annual_rent=rent*12; net=annual_rent-costs; gross=annual_rent/price*100; net_yield=net/price*100
            future=price*((1+growth/100)**years)
            result={"gross":gross,"net":net_yield,"annual_net":net,"future":future,"total_gain":future-price+net*years}
        except (ValueError,TypeError,OverflowError):
            flash("Enter valid positive property value, non-negative rent/costs and a 1–40 year horizon.")
    body="""<h1>Investment return calculator</h1><p class="muted">Scenario calculator only. Excludes financing, taxes, vacancy, transaction costs, maintenance surprises and local market uncertainty unless included in annual costs.</p><form method="post" class="card"><div class="grid"><div><label>Purchase price (₹)</label><input name="purchase_price" type="number" min="1" step="any" required value="{{request.form.get('purchase_price','')}}" ></div><div><label>Monthly rent (₹)</label><input name="monthly_rent" type="number" min="0" step="any" required value="{{request.form.get('monthly_rent','')}}"></div><div><label>Annual operating costs (₹)</label><input name="annual_costs" type="number" min="0" step="any" value="{{request.form.get('annual_costs','0')}}"></div><div><label>Annual appreciation (%)</label><input name="annual_appreciation" type="number" min="-50" max="100" step="any" value="{{request.form.get('annual_appreciation','5')}}"></div><div><label>Holding period (years)</label><input name="years" type="number" min="1" max="40" value="{{request.form.get('years','5')}}"></div></div><button>Calculate returns</button></form>{% if result %}<div class="grid"><div class="card"><small>Gross rental yield</small><div class="metric">{{'%.2f'|format(result.gross)}}%</div></div><div class="card"><small>Net operating yield</small><div class="metric">{{'%.2f'|format(result.net)}}%</div></div><div class="card"><small>Projected property value</small><div class="metric>₹{{'%.0f'|format(result.future)}}</div></div><div class="card"><small>Simple cumulative gain estimate</small><div class="metric">₹{{'%.0f'|format(result.total_gain)}}</div></div></div>{% endif %}"""
    return page("Investment calculator", body, result=result, request=request)
