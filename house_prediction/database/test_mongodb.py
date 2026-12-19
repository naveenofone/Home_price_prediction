import os
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
uri = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
client = MongoClient(uri, serverSelectionTimeoutMS=5000)
try:
    client.admin.command("ping")
    print("Local MongoDB is running and reachable.")
    print("Database:", os.getenv("MONGO_DB_NAME", "house_price_db"))
finally:
    client.close()
