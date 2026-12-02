
from fastapi import FastAPI

# Create FastAPI application
app = FastAPI(
    title="ScamShield AI",
    description="AI-Powered Scam and Phishing Detection Platform",
    version="1.0.0"
)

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
