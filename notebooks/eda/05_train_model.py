import joblib
from pathlib import Path
import csv
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT / "dataset" / "raw" / "SMSSpamCollection"
)


# ==========================================
# 2. TEXT CLEANING
# ==========================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================================
# 3. LOAD DATASET
# ==========================================

messages = []
labels = []

with open(DATASET_PATH, "r", encoding="utf-8") as file:

    for line in file:
        line = line.rstrip("\r\n")

        label, separator, message = line.partition("\t")

        if separator and label in ("ham", "spam"):
            messages.append(clean_text(message))
            labels.append(label)


# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)


# ==========================================
# 5. TF-IDF FEATURE EXTRACTION
# ==========================================

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# ==========================================
# 6. CREATE LOGISTIC REGRESSION MODEL
# ==========================================

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)


# ==========================================
# 7. TRAIN THE MODEL
# ==========================================

print("Training ScamShield AI model...")

model.fit(X_train_tfidf, y_train)

print("Model training completed!")
# Save trained model and TF-IDF vectorizer
MODEL_DIR = PROJECT_ROOT / "backend" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    model,
    MODEL_DIR / "sms_spam_model.joblib"
)

joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.joblib"
)

print("Model and vectorizer saved successfully!")

# ==========================================
# 8. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test_tfidf)


# ==========================================
# 9. EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("SCAMSHIELD AI - MODEL EVALUATION")
print("=" * 50)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        target_names=["Legitimate (Ham)", "Spam"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print("Labels order: Ham, Spam")
print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))


# ==========================================
# 10. TEST SAMPLE MESSAGES
# ==========================================

sample_messages = [
    "Congratulations! You have won a free prize. Claim now",
    "Hey, are you coming to college tomorrow?",
    "URGENT! Call now to claim your cash reward"
]

sample_cleaned = [
    clean_text(message) for message in sample_messages
]

sample_vectors = vectorizer.transform(sample_cleaned)

sample_predictions = model.predict(sample_vectors)

print("\nSample Predictions:")
print("-" * 50)

for message, prediction in zip(
    sample_messages,
    sample_predictions
):
    print("\nMessage:", message)
    print("Prediction:", prediction.upper())


print("\nScamShield AI model experiment completed!")
