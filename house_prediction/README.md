# HomePrice AI — Property Intelligence Suite

Flask + MongoDB home-price prediction app, extended with an authenticated valuation dashboard, property comparisons, PDF valuation reports, favourites, repeatable ML benchmarks, a city-level interactive map, and an investment-return scenario calculator.

## Run locally

1. Install Python 3.10+ and MongoDB Community Server.
2. From this directory, create an environment and install dependencies:

   `python -m venv .venv`
   `# Windows: .venv\\Scripts\\activate`
   `# macOS/Linux: source .venv/bin/activate`
   `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and set a unique `SECRET_KEY`, MongoDB URI and admin email.
4. Ensure MongoDB is running, then run `python app.py`.
5. Sign in and open `/features/`.

The original model artifact is expected at `models/house_price_model.pkl`. It was not present in the repository tree when this feature branch was prepared, so the existing prediction flow still requires that artifact to be supplied. The ML comparison page independently benchmarks four estimators against `dataset/cleaned_house_price.csv`.

## New feature routes

- `/features/` — personal dashboard and recent valuations
- `/features/compare` — compare up to four saved valuations
- `/features/report/<prediction_id>` — download a PDF for an owned valuation
- `/features/favourites` — manage saved properties
- `/features/favourite/<prediction_id>` — toggle favourite state
- `/features/models` — train/evaluate four models on a fixed holdout split
- `/features/map` — interactive city-level map of saved valuations
- `/features/investment` — gross/net rental yield and appreciation scenario

## Security and limitations

- Feature routes require a signed-in user and query valuation records scoped to that user.
- Prediction inputs are checked for finite values, reasonable numeric ranges and known categories.
- Production requires `SECRET_KEY`; set `SESSION_COOKIE_SECURE=true` behind HTTPS.
- Configure HTTPS, CSRF protection for all state-changing forms, login throttling, password reset, monitoring and a production WSGI server before public deployment.
- The map pins are city-centre approximations, not exact property coordinates.
- The investment calculator is a simplified scenario, not financial advice or a guaranteed return.
- The ML benchmark is an exploratory holdout comparison; it does not prove the deployed pickle model's performance. Use a time-aware/geographic split and independent market data before making model claims.
- PDF reports are indicative estimates, not certified valuations.

Run with Gunicorn in production (example): `gunicorn -c gunicorn_config.py app:app`.
