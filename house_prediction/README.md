# Home Price AI — Real Estate Intelligence Suite

Flask + MongoDB home valuation project with an account dashboard, saved properties, comparison, PDF valuation reports, model benchmarking, a city-level property map, and an investment scenario calculator.

## Run locally

1. Install Python 3.10+ and MongoDB Community Server.
2. From this directory, create a virtual environment and install:
   \`pip install -r requirements.txt\`
3. Copy \`.env.example\` to \`.env\` and set a long random \`SECRET_KEY\`, plus your MongoDB URI.
4. Ensure MongoDB is running and start the app:
   \`python app.py\`
5. Sign in and visit \`/features\`.

The feature suite reuses the existing Flask login and MongoDB connection. Saved properties are scoped to the signed-in user. If \`models/house_price_model.pkl\` is absent, saved-property valuations train a reproducible ExtraTrees fallback from \`dataset/cleaned_house_price.csv\`. Existing prediction routes still require the original model artifact.

## Feature notes

- Dashboard summarizes account prediction history and saved/favourite properties.
- Save a valuation, favourite it, compare 2–4 saved properties, and download a PDF.
- Model comparison benchmarks Random Forest, Extra Trees, and Histogram Gradient Boosting on one deterministic 80/20 holdout split. Metrics are dataset-specific, not a promise of future performance.
- Map pins are approximate city-centre markers, not exact property coordinates.
- Investment calculator is a scenario tool; it excludes tax, finance, vacancy and transaction costs.
- Reports are indicative estimates, not certified appraisals.

## Security / deployment

Use a unique secret in \`SECRET_KEY\`; never commit \`.env\`. Set \`COOKIE_SECURE=1\` behind HTTPS. Deploy with Gunicorn rather than Flask's development server. Configure HTTPS, MongoDB authentication/network restrictions, backups, reverse-proxy rate limiting, and monitoring. Add CSRF protection to all state-changing HTML/form endpoints before public production deployment; this release scopes JSON endpoints to authenticated sessions but does not implement a complete CSRF token workflow. Use a trusted deployment origin and keep dependencies updated.

## Data and model quality

The fallback model is a convenience, not a replacement for a documented training pipeline. Before relying on valuations, verify dataset source/licensing, geography and date coverage, leakage, outliers, and representativeness. Keep a reproducible train/validation/test process and publish MAE, RMSE, and R² by city/property segment. Do not interpret feature importance as causality.
