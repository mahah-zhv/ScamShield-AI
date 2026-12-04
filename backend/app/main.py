
from pathlib import Path
import re
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "backend" / "models"

# Load SMS model and vectorizer
sms_model = joblib.load(MODEL_DIR / "sms_spam_model.joblib")
sms_vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")

# Load Fake Job model
fake_job_package = joblib.load(MODEL_DIR / "fake_job_model.joblib")
fake_job_model = fake_job_package["model"]
FAKE_JOB_THRESHOLD = float(fake_job_package["threshold"])

# Text columns - same order as training
JOB_TEXT_COLUMNS = [
    "title",
    "location",
    "department",
    "salary_range",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

app = FastAPI(
    title="ScamShield AI",
    description="AI-Powered Scam and Phishing Detection Platform",
    version="1.1.0"
)


# Request models
class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


class FakeJobRequest(BaseModel):
    title: str = Field(default="", max_length=500)
    location: str = Field(default="", max_length=1000)
    department: str = Field(default="", max_length=1000)
    salary_range: str = Field(default="", max_length=1000)
    company_profile: str = Field(default="", max_length=10000)
    description: str = Field(default="", max_length=20000)
    requirements: str = Field(default="", max_length=10000)
    benefits: str = Field(default="", max_length=10000)
    employment_type: str = Field(default="", max_length=500)
    required_experience: str = Field(default="", max_length=500)
    required_education: str = Field(default="", max_length=500)
    industry: str = Field(default="", max_length=1000)
    function: str = Field(default="", max_length=1000)

    telecommuting: int = Field(default=0, ge=0, le=1)
    has_company_logo: int = Field(default=0, ge=0, le=1)
    has_questions: int = Field(default=0, ge=0, le=1)


# SMS preprocessing
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Fake Job preprocessing
def combine_job_text(data: dict) -> str:
    parts = []

    for column in JOB_TEXT_COLUMNS:
        value = str(data.get(column, "") or "").strip()

        if value and value.lower() != "nan":
            parts.append(f"{column}: {value}")

    return " ".join(parts)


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


# SMS prediction
@app.post("/predict")
def predict_message(request: MessageRequest):

    original_message = request.message
    cleaned_message = clean_text(original_message)

    if not cleaned_message:
        return {
            "error": "Please enter a message containing letters or numbers."
        }

    message_vector = sms_vectorizer.transform([cleaned_message])
    prediction = sms_model.predict(message_vector)[0]

    probabilities = sms_model.predict_proba(message_vector)[0]
    classes = list(sms_model.classes_)
    confidence = float(probabilities[classes.index(prediction)])

    risk_level = "High" if prediction == "spam" else "Low"

    return {
        "message": original_message,
        "prediction": prediction.upper(),
        "risk_level": risk_level,
        "confidence": round(confidence * 100, 2),
        "disclaimer": (
            "Experimental SMS spam classifier. "
            "It cannot guarantee scam detection."
        )
    }


# Fake Job prediction
@app.post("/predict/job")
def predict_fake_job(request: FakeJobRequest):

    job_data = request.model_dump()
    job_text = combine_job_text(job_data)

    if not job_text.strip():
        return {
            "error": "Please provide a job title or job description."
        }

    input_data = pd.DataFrame([{
        "job_text": job_text,
        "telecommuting": job_data["telecommuting"],
        "has_company_logo": job_data["has_company_logo"],
        "has_questions": job_data["has_questions"]
    }])

    probabilities = fake_job_model.predict_proba(input_data)[0]
    classes = list(fake_job_model.classes_)
    fraud_index = classes.index(1)

    fraud_probability = float(probabilities[fraud_index])
    is_fraudulent = fraud_probability >= FAKE_JOB_THRESHOLD

    return {
        "prediction": "FRAUDULENT" if is_fraudulent else "LEGITIMATE",
        "risk_level": "High" if is_fraudulent else "Low",
        "fraud_probability": round(fraud_probability * 100, 2),
        "decision_threshold": FAKE_JOB_THRESHOLD,
        "disclaimer": (
            "Experimental model trained on a historical job-posting dataset. "
            "This score is not proof of fraud. Verify the employer independently."
        )
    }
