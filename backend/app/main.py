
from pathlib import Path
import re
import joblib

from fastapi import FastAPI
from pydantic import BaseModel, Field

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "backend" / "models"

# Load saved ML model and TF-IDF vectorizer
model = joblib.load(MODEL_DIR / "sms_spam_model.joblib")
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")

# Create FastAPI application
app = FastAPI(
    title="ScamShield AI",
    description="AI-Powered Scam and Phishing Detection Platform",
    version="1.0.0"
)


# Request validation
class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


# Text preprocessing (must match training preprocessing)
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.get("/")
def home():
    return {
        "message": "Welcome to ScamShield AI!",
        "status": "Backend is running successfully"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "ScamShield AI"
    }


# ML prediction endpoint
@app.post("/predict")
def predict_message(request: MessageRequest):

    original_message = request.message
    cleaned_message = clean_text(original_message)

    if not cleaned_message:
        return {
            "error": "Please enter a message containing letters or numbers."
        }

    # Convert message into TF-IDF features
    message_vector = vectorizer.transform([cleaned_message])

    # Predict message category
    prediction = model.predict(message_vector)[0]

    # Get model probability for predicted class
    probabilities = model.predict_proba(message_vector)[0]
    classes = list(model.classes_)
    confidence = float(probabilities[classes.index(prediction)])

    # Initial risk categorization
    if prediction == "spam":
        risk_level = "High"
    else:
        risk_level = "Low"

    return {
        "message": original_message,
        "prediction": prediction.upper(),
        "risk_level": risk_level,
        "confidence": round(confidence * 100, 2),
        "disclaimer": "This is an experimental SMS spam classifier. It cannot guarantee scam detection."
    }
