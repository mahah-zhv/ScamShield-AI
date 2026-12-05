
import os

from dotenv import load_dotenv
from pymongo import MongoClient

# Load environment variables from the project root .env file
load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "scamshield_db")

if not MONGODB_URI:
    raise ValueError("MONGODB_URI is missing. Check your .env file.")

# Create MongoDB client
client = MongoClient(
    MONGODB_URI,
    serverSelectionTimeoutMS=5000
)

# Select database and collection
database = client[MONGODB_DATABASE]
analyses_collection = database["analyses"]


def check_mongodb_connection():
    """Check whether MongoDB Atlas is reachable."""
    client.admin.command("ping")
    return True
