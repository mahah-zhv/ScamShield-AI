
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pymongo.errors import PyMongoError

from backend.app.database import analyses_collection
from backend.app.explanation_engine import generate_explanation
from backend.app.url_features import extract_url_features


logger = logging.getLogger(__name__)


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "backend" / "models"


# =====================================================
# 2. LOAD MACHINE LEARNING MODELS
# =====================================================

sms_model = joblib.load(
    MODEL_DIR / "sms_spam_model.joblib"
)

sms_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer.joblib"
)


fake_job_package = joblib.load(
    MODEL_DIR / "fake_job_model.joblib"
)

fake_job_model = fake_job_package["model"]

FAKE_JOB_THRESHOLD = float(
    fake_job_package["threshold"]
)


url_package = joblib.load(
    MODEL_DIR / "phishing_url_model.joblib"
)

url_model = url_package["model"]

URL_FEATURE_COLUMNS = url_package["feature_columns"]

PHISHING_CLASS = 1


# =====================================================
# 3. RISK CONFIGURATION
# =====================================================

SMS_SPAM_THRESHOLD = 0.50
URL_PHISHING_THRESHOLD = 0.50
BORDERLINE_MARGIN = 0.10

RISK_LEVEL_RANK = {
    "Low": 1,
    "Medium": 2,
    "High": 3
}

MALICIOUS_PREDICTIONS = {
    "SPAM",
    "PHISHING",
    "FRAUDULENT"
}

DISCLAIMER = (
    "ScamShield AI provides experimental machine learning "
    "predictions. Risk scores are probability estimates, "
    "not proof of fraud or safety. Always verify information "
    "independently."
)


# =====================================================
# 4. RISK CALCULATION
# =====================================================

def calculate_risk_level(
    probability: float,
    threshold: float
) -> str:

    margin = probability - threshold

    if margin > BORDERLINE_MARGIN:
        return "High"

    if margin >= -BORDERLINE_MARGIN:
        return "Medium"

    return "Low"


def build_component_result(
    prediction: str,
    probability: float,
    threshold: float
) -> dict:

    probability = max(
        0.0,
        min(1.0, float(probability))
    )

    risk_level = calculate_risk_level(
        probability,
        threshold
    )

    return {
        "prediction": prediction,
        "risk_score": round(probability * 100, 2),
        "risk_level": risk_level,
        "classification_threshold": round(
            threshold * 100, 2
        ),
        "borderline": risk_level == "Medium"
    }


# =====================================================
# 5. FASTAPI APPLICATION
# =====================================================

app = FastAPI(
    title="ScamShield AI",
    description=(
        "AI-Powered Scam, Phishing URL "
        "and Fake Job Detection Platform"
    ),
    version="1.6.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://scamshield-ai-frontend.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# 6. REQUEST MODELS
# =====================================================

class MessageRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=10000
    )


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

    url: str = Field(
        min_length=1,
        max_length=4096
    )


class UnifiedAnalysisRequest(BaseModel):

    message: str | None = Field(
        default=None,
        max_length=10000
    )

    url: str | None = Field(
        default=None,
        max_length=4096
    )

    job: FakeJobRequest | None = None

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
# 7. JOB TEXT CONFIGURATION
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
# 8. TEXT CLEANING
# =====================================================

def clean_text(text: str) -> str:

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# =====================================================
# 9. JOB TEXT COMBINATION
# =====================================================

def combine_job_text(data: dict) -> str:

    parts = []

    for column in JOB_TEXT_COLUMNS:

        value = str(
            data.get(column, "") or ""
        ).strip()

        if value and value.lower() != "nan":

            parts.append(
                f"{column}: {value}"
            )

    return " ".join(parts)


# =====================================================
# 10. JOB INPUT NORMALIZATION
# =====================================================

def get_job_data(
    request: UnifiedAnalysisRequest
):

    if request.job is not None:

        job_data = request.job.model_dump()

        if not combine_job_text(job_data).strip():

            raise HTTPException(
                status_code=400,
                detail=(
                    "Please provide job title "
                    "or job description."
                )
            )

        return job_data

    if request.job_description is not None:

        description = request.job_description.strip()

        if not description:

            raise HTTPException(
                status_code=400,
                detail="Job description cannot be empty."
            )

        return FakeJobRequest(
            description=description
        ).model_dump()

    return None


# =====================================================
# 11. URL EXTRACTION AND ANALYSIS
# =====================================================

def extract_urls_from_message(message: str) -> list[str]:
    """Extract HTTP, HTTPS and www URLs from a message."""

    url_pattern = r"""(?i)\b(?:https?://|www\.)[^\s<>"']+"""

    urls = re.findall(url_pattern, message)

    cleaned_urls = []

    for url in urls:

        url = url.rstrip(".,!?;:)]}")

        if url.startswith("www."):
            url = "https://" + url

        if url:
            cleaned_urls.append(url)

    return list(dict.fromkeys(cleaned_urls))


def analyze_url_component(original_url: str) -> dict:
    """Analyse one URL using the phishing detection model."""

    features = extract_url_features(
        original_url
    )

    input_data = pd.DataFrame(
        [features],
        columns=URL_FEATURE_COLUMNS
    )

    prediction = int(
        url_model.predict(input_data)[0]
    )

    probabilities = url_model.predict_proba(
        input_data
    )[0]

    classes = list(url_model.classes_)

    phishing_index = classes.index(
        PHISHING_CLASS
    )

    phishing_probability = float(
        probabilities[phishing_index]
    )

    prediction_label = (
        "PHISHING"
        if prediction == PHISHING_CLASS
        else "LEGITIMATE"
    )

    result = build_component_result(
        prediction=prediction_label,
        probability=phishing_probability,
        threshold=URL_PHISHING_THRESHOLD
    )

    result["url"] = original_url

    return result


# =====================================================
# 12. OVERALL RISK AGGREGATION
# =====================================================

def calculate_overall_risk(
    components: dict
) -> dict:

    highest_risk_component = max(
        components,
        key=lambda component: (
            RISK_LEVEL_RANK[
                components[component]["risk_level"]
            ],
            components[component]["risk_score"]
        )
    )

    highest_result = components[
        highest_risk_component
    ]

    return {
        "overall_risk_score": highest_result["risk_score"],
        "overall_risk_level": highest_result["risk_level"],
        "highest_risk_component": highest_risk_component
    }


# =====================================================
# 13. AI EXPLANATION VALIDATION
# =====================================================

def clean_ai_explanation(
    ai_explanation: dict,
    components: dict,
    disclaimer: str
) -> dict:

    if not isinstance(ai_explanation, dict):
        ai_explanation = {}

    warning_signs = ai_explanation.get(
        "warning_signs", []
    )

    safety_tips = ai_explanation.get(
        "safety_tips", []
    )

    if not isinstance(warning_signs, list):
        warning_signs = []

    if not isinstance(safety_tips, list):
        safety_tips = []

    invalid_phrases = [
        "exact suspicious phrase",
        "why it may be suspicious",
        "placeholder",
        "insert warning",
        "no suspicious evidence"
    ]

    warning_signs = [
        warning.strip()
        for warning in warning_signs
        if isinstance(warning, str)
        and warning.strip()
        and not any(
            phrase in warning.lower()
            for phrase in invalid_phrases
        )
    ]

    has_malicious_prediction = any(
        result.get("prediction") in MALICIOUS_PREDICTIONS
        for result in components.values()
    )

    if not has_malicious_prediction:
        warning_signs = []

    summary = ai_explanation.get("summary", "")

    if not isinstance(summary, str):
        summary = ""

    summary = summary.replace(
        "HAM (Highly Acceptable Mail)",
        "HAM (legitimate message)"
    )

    summary = summary.replace(
        "HAM (Highly Acceptable Message)",
        "HAM (legitimate message)"
    )

    return {
        "summary": summary,
        "warning_signs": warning_signs,
        "safety_tips": [
            tip.strip()
            for tip in safety_tips
            if isinstance(tip, str) and tip.strip()
        ],
        "limitations": disclaimer
    }


# =====================================================
# 14. HOME ENDPOINT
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
# 15. HEALTH CHECK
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
# 16. SMS SPAM DETECTION
# =====================================================

@app.post("/predict")
def predict_message(
    request: MessageRequest
):

    original_message = request.message

    cleaned_message = clean_text(
        original_message
    )

    if not cleaned_message:

        raise HTTPException(
            status_code=400,
            detail="Please enter a valid message."
        )

    message_vector = sms_vectorizer.transform(
        [cleaned_message]
    )

    prediction = sms_model.predict(
        message_vector
    )[0]

    probabilities = sms_model.predict_proba(
        message_vector
    )[0]

    classes = list(sms_model.classes_)

    spam_index = classes.index("spam")

    spam_probability = float(
        probabilities[spam_index]
    )

    result = build_component_result(
        prediction=str(prediction).upper(),
        probability=spam_probability,
        threshold=SMS_SPAM_THRESHOLD
    )

    return {
        "message": original_message,
        **result,
        "disclaimer": DISCLAIMER
    }


# =====================================================
# 17. FAKE JOB DETECTION
# =====================================================

@app.post("/predict/job")
def predict_fake_job(
    request: FakeJobRequest
):

    job_data = request.model_dump()

    job_text = combine_job_text(job_data)

    if not job_text.strip():

        raise HTTPException(
            status_code=400,
            detail="Please provide job details."
        )

    input_data = pd.DataFrame([{
        "job_text": job_text,
        "telecommuting": job_data["telecommuting"],
        "has_company_logo": job_data["has_company_logo"],
        "has_questions": job_data["has_questions"]
    }])

    probabilities = fake_job_model.predict_proba(
        input_data
    )[0]

    classes = list(fake_job_model.classes_)

    fraud_index = classes.index(1)

    fraud_probability = float(
        probabilities[fraud_index]
    )

    prediction = (
        "FRAUDULENT"
        if fraud_probability >= FAKE_JOB_THRESHOLD
        else "LEGITIMATE"
    )

    result = build_component_result(
        prediction=prediction,
        probability=fraud_probability,
        threshold=FAKE_JOB_THRESHOLD
    )

    return {
        **result,
        "decision_threshold": FAKE_JOB_THRESHOLD,
        "disclaimer": DISCLAIMER
    }


# =====================================================
# 18. PHISHING URL DETECTION
# =====================================================

@app.post("/predict/url")
def predict_phishing_url(
    request: URLRequest
):

    original_url = request.url.strip()

    if not original_url:

        raise HTTPException(
            status_code=400,
            detail="Please provide a URL."
        )

    try:

        result = analyze_url_component(
            original_url
        )

    except (ValueError, TypeError) as error:

        raise HTTPException(
            status_code=400,
            detail=f"Unable to analyse URL: {str(error)}"
        )

    return {
        "url": original_url,
        **result,
        "features_analyzed": len(URL_FEATURE_COLUMNS),
        "disclaimer": DISCLAIMER
    }


# =====================================================
# 19. UNIFIED ANALYSIS ENDPOINT
# =====================================================

@app.post("/analyze")
def analyze_all(
    request: UnifiedAnalysisRequest
):

    components = {}
    original_inputs = {}

    # ---------------------------------------------
    # A. SMS ANALYSIS
    # ---------------------------------------------

    if request.message is not None:

        original_message = request.message.strip()

        if not original_message:

            raise HTTPException(
                status_code=400,
                detail="Message cannot be empty."
            )

        cleaned_message = clean_text(
            original_message
        )

        if not cleaned_message:

            raise HTTPException(
                status_code=400,
                detail="Please enter a valid message."
            )

        message_vector = sms_vectorizer.transform(
            [cleaned_message]
        )

        prediction = sms_model.predict(
            message_vector
        )[0]

        probabilities = sms_model.predict_proba(
            message_vector
        )[0]

        classes = list(sms_model.classes_)

        spam_index = classes.index("spam")

        spam_probability = float(
            probabilities[spam_index]
        )

        components["message"] = build_component_result(
            prediction=str(prediction).upper(),
            probability=spam_probability,
            threshold=SMS_SPAM_THRESHOLD
        )

        original_inputs["message"] = original_message

    # ---------------------------------------------
    # B. AUTOMATIC + DIRECT URL ANALYSIS
    # ---------------------------------------------

    urls_to_analyze = []

    # Direct URL supplied by the user
    if request.url is not None:

        original_url = request.url.strip()

        if not original_url:

            raise HTTPException(
                status_code=400,
                detail="URL cannot be empty."
            )

        urls_to_analyze.append(original_url)

    # Automatically extract URLs from message
    if request.message is not None:

        extracted_urls = extract_urls_from_message(
            request.message
        )

        urls_to_analyze.extend(extracted_urls)

    # Remove duplicate URLs
    urls_to_analyze = list(
        dict.fromkeys(urls_to_analyze)
    )

    # Analyse all detected URLs
    for index, original_url in enumerate(urls_to_analyze):

        try:

            url_result = analyze_url_component(
                original_url
            )

        except (ValueError, TypeError) as error:

            raise HTTPException(
                status_code=400,
                detail=f"Unable to analyse URL: {str(error)}"
            )

        component_name = (
            "url" if index == 0
            else f"url_{index + 1}"
        )

        components[component_name] = url_result

    if urls_to_analyze:

        original_inputs["url"] = urls_to_analyze[0]

        original_inputs["extracted_urls"] = (
            urls_to_analyze
        )

    # ---------------------------------------------
    # C. FAKE JOB ANALYSIS
    # ---------------------------------------------

    job_data = get_job_data(request)

    if job_data is not None:

        job_text = combine_job_text(job_data)

        input_data = pd.DataFrame([{
            "job_text": job_text,
            "telecommuting": job_data["telecommuting"],
            "has_company_logo": job_data["has_company_logo"],
            "has_questions": job_data["has_questions"]
        }])

        probabilities = fake_job_model.predict_proba(
            input_data
        )[0]

        classes = list(fake_job_model.classes_)

        fraud_index = classes.index(1)

        fraud_probability = float(
            probabilities[fraud_index]
        )

        prediction_label = (
            "FRAUDULENT"
            if fraud_probability >= FAKE_JOB_THRESHOLD
            else "LEGITIMATE"
        )

        components["job"] = build_component_result(
            prediction=prediction_label,
            probability=fraud_probability,
            threshold=FAKE_JOB_THRESHOLD
        )

        original_inputs["job"] = job_data

    # ---------------------------------------------
    # D. INPUT VALIDATION
    # ---------------------------------------------

    if not components:

        raise HTTPException(
            status_code=400,
            detail=(
                "Please provide at least one input: "
                "message, URL, job or job description."
            )
        )

    # ---------------------------------------------
    # E. OVERALL RISK CALCULATION
    # ---------------------------------------------

    overall_risk = calculate_overall_risk(
        components
    )

    # ---------------------------------------------
    # F. BUILD RESPONSE
    # ---------------------------------------------

    response_data = {
        "project": "ScamShield AI",
        "version": "1.6.0",
        "components": components,
        "detected_urls": urls_to_analyze,
        **overall_risk,
        "explanation": None,
        "disclaimer": DISCLAIMER
    }

    # ---------------------------------------------
    # G. AI EXPLANATION
    # ---------------------------------------------

    if request.include_explanation:

        try:

            ai_explanation = generate_explanation(
                response_data,
                original_inputs,
                request.language
            )

            response_data["explanation"] = (
                clean_ai_explanation(
                    ai_explanation,
                    components,
                    DISCLAIMER
                )
            )

        except RuntimeError:

            logger.exception(
                "AI explanation generation failed"
            )

            raise HTTPException(
                status_code=503,
                detail="AI explanation service is unavailable."
            )

    # ---------------------------------------------
    # H. SAVE ANALYSIS TO MONGODB
    # ---------------------------------------------

    analysis_document = {
        "created_at": datetime.now(timezone.utc),
        "inputs": original_inputs,
        "result": response_data
    }

    try:

        insert_result = analyses_collection.insert_one(
            analysis_document
        )

        response_data["analysis_id"] = str(
            insert_result.inserted_id
        )

        response_data["created_at"] = (
            analysis_document["created_at"].isoformat()
        )

    except PyMongoError:

        logger.exception("MongoDB insert failed")

        raise HTTPException(
            status_code=503,
            detail=(
                "Analysis completed, but the result "
                "could not be saved to MongoDB."
            )
        )

    return response_data


# =====================================================
# 20. ANALYSIS HISTORY ENDPOINT
# =====================================================

@app.get("/history")
def get_analysis_history(
    limit: int = Query(default=10, ge=1, le=100),
    skip: int = Query(default=0, ge=0)
):

    try:

        total_records = analyses_collection.count_documents({})

        records = list(
            analyses_collection.find()
            .sort("created_at", -1)
            .skip(skip)
            .limit(limit)
        )

        history = []

        for record in records:

            history.append({
                "analysis_id": str(record["_id"]),
                "created_at": record["created_at"].isoformat(),
                "inputs": record.get("inputs", {}),
                "result": record.get("result", {})
            })

        return {
            "total_records": total_records,
            "limit": limit,
            "skip": skip,
            "returned_records": len(history),
            "history": history
        }

    except PyMongoError:

        logger.exception(
            "MongoDB history retrieval failed"
        )

        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve analysis history."
        )
