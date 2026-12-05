
from pathlib import Path
import re
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.app.explanation_engine import generate_explanation
from backend.app.url_features import extract_url_features


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "backend" / "models"


# =====================================================
# 2. LOAD MACHINE LEARNING MODELS
# =====================================================

# SMS Spam Detection
sms_model = joblib.load(MODEL_DIR / "sms_spam_model.joblib")
sms_vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")

# Fake Job Detection
fake_job_package = joblib.load(MODEL_DIR / "fake_job_model.joblib")

fake_job_model = fake_job_package["model"]
FAKE_JOB_THRESHOLD = float(fake_job_package["threshold"])

# Phishing URL Detection
url_package = joblib.load(MODEL_DIR / "phishing_url_model.joblib")

url_model = url_package["model"]
URL_FEATURE_COLUMNS = url_package["feature_columns"]

PHISHING_CLASS = 1


# =====================================================
# 3. APPLICATION CONFIGURATION
# =====================================================

app = FastAPI(
    title="ScamShield AI",
    description=(
        "AI-Powered Scam, Phishing URL and Fake Job Detection Platform"
    ),
    version="1.3.0"
)


# =====================================================
# 4. REQUEST VALIDATION MODELS
# =====================================================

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


class URLRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4096)


class UnifiedAnalysisRequest(BaseModel):

    message: str | None = Field(
        default=None,
        max_length=10000
    )

    url: str | None = Field(
        default=None,
        max_length=4096
    )

    # Full job posting
    job: FakeJobRequest | None = None

    # NEW: Simple job description support
    job_description: str | None = Field(
        default=None,
        max_length=20000
    )

    include_explanation: bool = False

    language: str = Field(
        default="English",
        max_length=30
    )


# =====================================================
# 5. FAKE JOB TEXT FEATURE CONFIGURATION
# =====================================================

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


# =====================================================
# 6. TEXT PREPROCESSING FUNCTIONS
# =====================================================

def clean_text(text: str) -> str:

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def combine_job_text(data: dict) -> str:

    parts = []

    for column in JOB_TEXT_COLUMNS:

        value = str(data.get(column, "") or "").strip()

        if value and value.lower() != "nan":
            parts.append(f"{column}: {value}")

    return " ".join(parts)


# =====================================================
# 7. JOB INPUT NORMALIZATION
# =====================================================

def get_job_data(request: UnifiedAnalysisRequest):

    # Support full job object
    if request.job is not None:

        job_data = request.job.model_dump()

        if not combine_job_text(job_data).strip():
            raise HTTPException(
                status_code=400,
                detail="Please provide job title or description."
            )

        return job_data

    # Support simple job_description
    if request.job_description is not None:

        description = request.job_description.strip()

        if not description:
            raise HTTPException(
                status_code=400,
                detail="Job description cannot be empty."
            )

        job_data = FakeJobRequest(
            description=description
        ).model_dump()

        return job_data

    return None


# =====================================================
# 8. HOME ENDPOINT
# =====================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to ScamShield AI!",
        "status": "Backend is running successfully",
        "available_detection_models": [
            "SMS Spam Detection",
            "Phishing URL Detection",
            "Fake Job Detection"
        ]
    }


# =====================================================
# 9. HEALTH CHECK ENDPOINT
# =====================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "project": "ScamShield AI",
        "models_loaded": {
            "sms_detection": True,
            "phishing_url_detection": True,
            "fake_job_detection": True
        }
    }


# =====================================================
# 10. SMS SPAM DETECTION
# =====================================================

@app.post("/predict")
def predict_message(request: MessageRequest):

    original_message = request.message
    cleaned_message = clean_text(original_message)

    if not cleaned_message:

        raise HTTPException(
            status_code=400,
            detail="Please enter a message containing letters or numbers."
        )

    message_vector = sms_vectorizer.transform([cleaned_message])

    prediction = sms_model.predict(message_vector)[0]

    probabilities = sms_model.predict_proba(message_vector)[0]

    classes = list(sms_model.classes_)

    confidence = float(
        probabilities[classes.index(prediction)]
    )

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


# =====================================================
# 11. FAKE JOB OFFER DETECTION
# =====================================================

@app.post("/predict/job")
def predict_fake_job(request: FakeJobRequest):

    job_data = request.model_dump()

    job_text = combine_job_text(job_data)

    if not job_text.strip():

        raise HTTPException(
            status_code=400,
            detail="Please provide a job title or job description."
        )

    input_data = pd.DataFrame([{
        "job_text": job_text,
        "telecommuting": job_data["telecommuting"],
        "has_company_logo": job_data["has_company_logo"],
        "has_questions": job_data["has_questions"]
    }])

    probabilities = fake_job_model.predict_proba(input_data)[0]

    classes = list(fake_job_model.classes_)

    fraud_index = classes.index(1)

    fraud_probability = float(
        probabilities[fraud_index]
    )

    is_fraudulent = (
        fraud_probability >= FAKE_JOB_THRESHOLD
    )

    return {
        "prediction": (
            "FRAUDULENT" if is_fraudulent else "LEGITIMATE"
        ),
        "risk_level": (
            "High" if is_fraudulent else "Low"
        ),
        "fraud_probability": round(
            fraud_probability * 100, 2
        ),
        "decision_threshold": FAKE_JOB_THRESHOLD,
        "disclaimer": (
            "Experimental model trained on a historical job-posting dataset. "
            "This score is not proof of fraud. "
            "Verify the employer independently."
        )
    }


# =====================================================
# 12. PHISHING URL DETECTION
# =====================================================

@app.post("/predict/url")
def predict_phishing_url(request: URLRequest):

    original_url = request.url.strip()

    if not original_url:

        raise HTTPException(
            status_code=400,
            detail="Please provide a URL."
        )

    try:

        features = extract_url_features(original_url)

        input_data = pd.DataFrame(
            [features],
            columns=URL_FEATURE_COLUMNS
        )

        prediction = int(
            url_model.predict(input_data)[0]
        )

        probabilities = url_model.predict_proba(input_data)[0]

        classes = list(url_model.classes_)

        phishing_index = classes.index(PHISHING_CLASS)

        phishing_probability = float(
            probabilities[phishing_index]
        )

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=400,
            detail=f"Unable to analyse the URL: {str(error)}"
        )

    is_phishing = prediction == PHISHING_CLASS

    return {
        "url": original_url,
        "prediction": (
            "PHISHING" if is_phishing else "LEGITIMATE"
        ),
        "risk_level": (
            "High" if is_phishing else "Low"
        ),
        "phishing_probability": round(
            phishing_probability * 100, 2
        ),
        "features_analyzed": len(URL_FEATURE_COLUMNS),
        "disclaimer": (
            "Experimental phishing URL classifier. "
            "The model score is not proof that a website is malicious. "
            "The URL is analyzed using static features and is not opened."
        )
    }


# =====================================================
# 13. UNIFIED SCAM ANALYSIS + GENAI EXPLANATION
# =====================================================

@app.post("/analyze")
def analyze_all(request: UnifiedAnalysisRequest):

    components = {}

    # =========================================
    # 1. SMS SCAM ANALYSIS
    # =========================================

    if request.message is not None:

        original_message = request.message.strip()

        if not original_message:

            raise HTTPException(
                status_code=400,
                detail="Message cannot be empty."
            )

        cleaned_message = clean_text(original_message)

        if not cleaned_message:

            raise HTTPException(
                status_code=400,
                detail="Message must contain letters or numbers."
            )

        message_vector = sms_vectorizer.transform(
            [cleaned_message]
        )

        sms_prediction = sms_model.predict(
            message_vector
        )[0]

        sms_probabilities = sms_model.predict_proba(
            message_vector
        )[0]

        sms_classes = list(sms_model.classes_)

        spam_index = sms_classes.index("spam")

        spam_probability = float(
            sms_probabilities[spam_index]
        )

        components["message"] = {
            "prediction": str(sms_prediction).upper(),
            "risk_score": round(spam_probability * 100, 2)
        }

    # =========================================
    # 2. PHISHING URL ANALYSIS
    # =========================================

    if request.url is not None:

        original_url = request.url.strip()

        if not original_url:

            raise HTTPException(
                status_code=400,
                detail="URL cannot be empty."
            )

        try:

            url_features = extract_url_features(
                original_url
            )

            url_input = pd.DataFrame(
                [url_features],
                columns=URL_FEATURE_COLUMNS
            )

            url_prediction = int(
                url_model.predict(url_input)[0]
            )

            url_probabilities = url_model.predict_proba(
                url_input
            )[0]

            url_classes = list(url_model.classes_)

            phishing_index = url_classes.index(
                PHISHING_CLASS
            )

            phishing_probability = float(
                url_probabilities[phishing_index]
            )

            components["url"] = {
                "prediction": (
                    "PHISHING"
                    if url_prediction == PHISHING_CLASS
                    else "LEGITIMATE"
                ),
                "risk_score": round(
                    phishing_probability * 100, 2
                )
            }

        except (ValueError, TypeError) as error:

            raise HTTPException(
                status_code=400,
                detail=f"Unable to analyse URL: {str(error)}"
            )

    # =========================================
    # 3. FAKE JOB ANALYSIS
    # =========================================

    # Supports BOTH job and job_description

    job_data = get_job_data(request)

    if job_data is not None:

        job_text = combine_job_text(job_data)

        job_input = pd.DataFrame([{
            "job_text": job_text,
            "telecommuting": job_data["telecommuting"],
            "has_company_logo": job_data["has_company_logo"],
            "has_questions": job_data["has_questions"]
        }])

        job_probabilities = fake_job_model.predict_proba(
            job_input
        )[0]

        job_classes = list(fake_job_model.classes_)

        fraud_index = job_classes.index(1)

        fraud_probability = float(
            job_probabilities[fraud_index]
        )

        is_fraudulent = (
            fraud_probability >= FAKE_JOB_THRESHOLD
        )

        components["job"] = {
            "prediction": (
                "FRAUDULENT"
                if is_fraudulent
                else "LEGITIMATE"
            ),
            "risk_score": round(
                fraud_probability * 100, 2
            ),
            "decision_threshold": FAKE_JOB_THRESHOLD
        }

    # =========================================
    # 4. VALIDATE INPUT
    # =========================================

    if not components:

        raise HTTPException(
            status_code=400,
            detail=(
                "Provide at least one message, URL, "
                "or job posting."
            )
        )

    # =========================================
    # 5. UNIFIED RISK SCORING
    # =========================================

    highest_risk_component = max(
        components,
        key=lambda item: components[item]["risk_score"]
    )

    overall_score = components[
        highest_risk_component
    ]["risk_score"]

    if overall_score >= 70:
        overall_level = "High"

    elif overall_score >= 30:
        overall_level = "Medium"

    else:
        overall_level = "Low"

    # =========================================
    # 6. PREPARE ML ANALYSIS RESPONSE
    # =========================================

    response_data = {
        "overall_risk_score": overall_score,
        "overall_risk_level": overall_level,
        "highest_risk_component": highest_risk_component,
        "components_analyzed": list(components.keys()),
        "component_results": components,
        "scoring_method": (
            "Maximum component risk score. "
            "The highest individual risk is used so that "
            "a high-risk result is not diluted by other inputs."
        ),
        "disclaimer": (
            "ScamShield AI uses experimental machine-learning models. "
            "Scores are estimates, not proof of fraud or safety. "
            "Verify suspicious messages, websites, and employers independently."
        )
    }

    # =========================================
    # 7. GENERATE GENAI EXPLANATION
    # =========================================

    if request.include_explanation:

        original_inputs = {}

        if request.message is not None:
            original_inputs["message"] = request.message

        if request.url is not None:
            original_inputs["url"] = request.url

        if job_data is not None:
            original_inputs["job"] = job_data

        try:

            ai_explanation = generate_explanation(
                analysis_result=response_data,
                original_inputs=original_inputs,
                language=request.language
            )

            response_data["ai_explanation"] = ai_explanation

        except RuntimeError as error:

            raise HTTPException(
                status_code=503,
                detail=(
                    "AI explanation service unavailable. "
                    "Check whether Ollama is running. "
                    f"Details: {str(error)}"
                )
            )

    return response_data


# =====================================================
# END OF SCAMSHIELD AI API
# =====================================================
