# ScamShield AI 🛡️

### AI-Powered Scam, Phishing URL & Fake Job Detection Platform

**ScamShield AI** is a full-stack cybersecurity application that combines Machine Learning and Generative AI to identify potentially suspicious messages, phishing URLs, and fraudulent job advertisements.

It provides risk scores, component-level predictions, AI-generated security explanations, warning signs, safety recommendations, and MongoDB-backed analysis history.

<p align="center">
  <a href="https://scamshield-ai-frontend.onrender.com">Live Demo</a> ·
  <a href="https://scamshield-ai-api-q4v6.onrender.com/docs">API Documentation</a> ·
  <a href="https://github.com/mahah-zhv/ScamShield-AI">GitHub Repository</a>
</p>

## 🚀 Live Application

| Service | Link |
|---|---|
| Frontend | https://scamshield-ai-frontend.onrender.com |
| Backend API | https://scamshield-ai-api-q4v6.onrender.com |
| Swagger API Docs | https://scamshield-ai-api-q4v6.onrender.com/docs |
| Health Check | https://scamshield-ai-api-q4v6.onrender.com/health |

## ✨ Key Features

### 1. SMS & Message Spam Detection
- Classifies messages as SPAM or HAM.
- Uses NLP preprocessing and TF-IDF.
- Generates probability-based risk scores.

### 2. Phishing URL Detection
- Analyses URL structure and lexical features.
- Automatically extracts supported URLs from messages.
- Supports multiple URLs in a single message.
- Classifies URLs as PHISHING or LEGITIMATE.
- Does not visit submitted websites.

### 3. Fake Job Detection
- Analyses job titles, descriptions, company information, requirements, and other job details.
- Detects potentially fraudulent recruitment advertisements.
- Classifies postings as FRAUDULENT or LEGITIMATE.

### 4. Generative AI Security Explanation
- Explains model predictions in natural language.
- Identifies warning signs from submitted content.
- Provides practical safety recommendations.
- Supports English and Tamil explanations.
- Uses Groq-hosted inference and supports local Ollama configuration.

### 5. Risk Assessment
- Component-level risk scores.
- Low, Medium, and High risk classification.
- Identifies the highest-risk component.
- Highlights borderline predictions.

### 6. Security Dashboard & History
- Stores analyses in MongoDB.
- Displays recent threat activity.
- Retrieves previously saved analysis records.

## 🧠 How It Works

1. User submits a message, URL, or job advertisement.
2. React frontend sends the request to FastAPI.
3. Backend preprocesses the input.
4. Relevant ML models analyse the content.
5. URLs embedded in messages are automatically extracted and analysed.
6. Risk aggregation identifies the highest-risk component.
7. Generative AI creates an explanation when requested.
8. MongoDB stores the analysis.
9. Frontend displays the results and recent history.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User] --> B[React Frontend]
    B --> C[FastAPI Backend]
    C --> D[SMS Spam Model]
    C --> E[Phishing URL Model]
    C --> F[Fake Job Model]
    C --> G[AI Explanation Engine]
    G --> H[Groq / Ollama]
    D --> I[Risk Aggregation]
    E --> I
    F --> I
    H --> J[Security Explanation]
    I --> K[API Response]
    J --> K
    C --> L[MongoDB Atlas]
    L --> M[Analysis History]
    K --> B
    M --> B
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Machine Learning | Scikit-learn, Joblib |
| NLP | TF-IDF, text preprocessing |
| Backend | FastAPI, Pydantic, Uvicorn |
| Generative AI | Groq API, Ollama |
| Database | MongoDB Atlas, PyMongo |
| Frontend | React, Vite, CSS |
| Deployment | Render |
| Version Control | Git, GitHub |

## 📊 Machine Learning Results

### SMS Spam Classifier

Recorded evaluation on the held-out test dataset:

| Metric | HAM | SPAM |
|---|---:|---:|
| Precision | 0.99 | 0.92 |
| Recall | 0.99 | 0.94 |
| F1-score | 0.99 | 0.93 |

- Dataset: SMS Spam Collection
- Total messages: 5,574
- TF-IDF vocabulary size: 5,000
- Recorded test accuracy: **98.12%**
- Confusion matrix: `[[954, 12], [9, 140]]`

These are results from the recorded test split and do not guarantee real-world detection performance.

### Phishing URL Classifier

Uses engineered URL features, including:
- URL and domain length
- HTTPS indicator
- IP address indicator
- Digit, letter, and punctuation counts
- Subdomain count
- Path and query characteristics

### Fake Job Classifier

Uses combined job-posting text and structured job attributes with a saved model decision threshold.

## 🔌 API Endpoints

Base URL: `https://scamshield-ai-api-q4v6.onrender.com`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome and available models |
| GET | `/health` | Backend health check |
| POST | `/predict` | SMS spam detection |
| POST | `/predict/url` | Phishing URL detection |
| POST | `/predict/job` | Fake job detection |
| POST | `/analyze` | Unified analysis |
| GET | `/history` | Retrieve analysis history |

### Example Unified Analysis Request

```json
{
  "message": "Your account needs verification. Visit http://secure-bank-verify.example.com",
  "include_explanation": true,
  "language": "English"
}
```

For complete request schemas and response examples, visit the Swagger documentation:

https://scamshield-ai-api-q4v6.onrender.com/docs

## 💻 Run Locally

### Prerequisites
- Python
- Node.js and npm
- Git
- MongoDB connection string
- Groq API key or local Ollama installation

### 1. Clone the repository

```bash
git clone https://github.com/mahah-zhv/ScamShield-AI.git
cd ScamShield-AI
```

### 2. Create Python environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Run from the project root:

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
MONGODB_URI=your_mongodb_connection_string
MONGODB_DATABASE=scamshield_db

AI_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
AI_TIMEOUT=120
```

Never commit `.env` or expose API keys.

### 5. Run the backend

From the project root:

```bash
uvicorn backend.app.main:app --reload
```

Backend: `http://127.0.0.1:8000`

API documentation: `http://127.0.0.1:8000/docs`

### 6. Run the frontend

Open another terminal:

```bash
cd frontend
npm install
```

Create `frontend/.env`:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Start the development server:

```bash
npm run dev
```

Open the local URL shown by Vite, usually `http://localhost:5173`.

## ☁️ Deployment

The application is deployed using Render:

- **Frontend:** React/Vite static site.
- **Backend:** FastAPI web service.
- **Database:** MongoDB Atlas.
- **AI explanation:** Groq API in the deployed configuration.

Backend start command:

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT
```

Configure `VITE_API_BASE_URL` with the deployed backend URL in the frontend service's environment settings.

## 📁 Repository Structure

```text
ScamShield-AI/
├── backend/
│   ├── app/
│   │   ├── database.py
│   │   ├── explanation_engine.py
│   │   ├── main.py
│   │   └── url_features.py
│   └── models/
├── docs/
│   └── images/
├── frontend/
│   ├── public/
│   └── src/
│       ├── assets/
│       ├── services/
│       ├── App.jsx
│       └── App.css
├── notebooks/
│   ├── eda/
│   ├── fake_job/
│   └── phishing_url/
├── requirements.txt
├── .gitignore
└── README.md
```

## 🧪 Testing & Verification

The deployed application has been manually tested for:

- SMS spam and legitimate-message classification.
- Phishing URL prediction.
- Automatic URL extraction from messages.
- Multiple URL analysis through the backend API.
- Fake job and legitimate job examples.
- AI-generated security explanations.
- MongoDB history persistence and retrieval.
- Live frontend display of risk results and analysis history.

## ⚠️ Limitations & Responsible Use

- ScamShield AI is an experimental decision-support tool.
- Predictions can produce false positives and false negatives.
- A high risk score is not proof of fraud; a low score is not proof of safety.
- URL predictions use extracted features and do not verify the live reputation of a website.
- Automatic message URL extraction currently targets `http://`, `https://`, and `www.` links.
- AI-generated explanations may be incomplete or inaccurate.
- Do not submit passwords, OTPs, or other sensitive personal information.
- Always verify suspicious messages, websites, and job offers through official channels.

## 🔮 Future Improvements

- Expand URL extraction and normalization.
- Improve evaluation with larger and more diverse datasets.
- Add model explainability and probability calibration.
- Improve multilingual support.
- Add automated frontend and backend tests.
- Strengthen production security with authentication and rate limiting.
- Add advanced dashboard filters and export options.

## 🙌 Acknowledgements

Developed as a hands-on learning project to explore Machine Learning, Generative AI, Cybersecurity, full-stack development, API integration, database management, and cloud deployment.

---

**ScamShield AI — Intelligent Cyber Defence Powered by Machine Learning & AI.**
## 📸 Project Screenshots

### 1. ScamShield AI Dashboard
![ScamShield Dashboard](docs/images/scamshield-dashboard.png)

### 2. Scam Detection Result
![ScamShield Detection](docs/images/scamshield-detection.png)

### 3. Database Intelligence
![Database Intelligence](docs/images/Database%20Intelligence.png)

### 4. Phishing Classification Report
![Phishing Classification Report](docs/images/phishing_classification_report.png)

### 5. Phishing Confusion Matrix
![Phishing Confusion Matrix](docs/images/phishing_confusion_matrix.png)