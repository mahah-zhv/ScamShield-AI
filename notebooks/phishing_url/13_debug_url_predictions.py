from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.url_features import extract_url_features

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "backend" / "models" / "phishing_url_model.joblib"

package = joblib.load(MODEL_PATH)

model = package["model"]
feature_columns = package["feature_columns"]

test_urls = [
    "https://www.google.com/",
    "https://www.wikipedia.org/",
    "https://www.microsoft.com/",
    "http://secure-login-account-update.example.com/signin"
]

print("\n========== MODEL INFORMATION ==========")
print("Model:", package["model_name"])
print("Model classes:", model.classes_)
print("Feature count:", len(feature_columns))

for url in test_urls:
    features = extract_url_features(url)

    X = pd.DataFrame(
        [[features[column] for column in feature_columns]],
        columns=feature_columns
    )

    probabilities = model.predict_proba(X)[0]
    prediction = model.predict(X)[0]

    print("\n======================================")
    print("URL:", url)
    print("Extracted features:")

    for column, value in features.items():
        print(f"{column}: {value}")

    print("\nPrediction:", prediction)
    print("Class probabilities:")

    for class_label, probability in zip(model.classes_, probabilities):
        print(f"Class {class_label}: {probability * 100:.4f}%")