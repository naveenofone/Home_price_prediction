import os

# Server socket
port = os.environ.get("PORT", "5000")
bind = f"0.0.0.0:{port}"

# Worker processes
workers = int(os.environ.get("WEB_CONCURRENCY", 2))
threads = 2
worker_class = "gthread"

# Timeout: Allow up to 120s for loading large machine learning model
timeout = 120
keepalive = 5

# Preload application to save memory when sharing ML model
preload_app = True

# Logging
accesslog = "-"
errorlog = "-"
loglevel = "info"
