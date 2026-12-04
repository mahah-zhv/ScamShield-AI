from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.url_features import extract_url_features

MODEL_PATH = ROOT / "backend" / "models" / "phishing_url_model.joblib"

package = joblib.load(MODEL_PATH)

model = package["model"]
feature_columns = package["feature_columns"]

# Get Logistic Regression and StandardScaler
print("\nPipeline step names:", model.named_steps.keys())
classifier = model.named_steps["classifier"]
scaler = model.named_steps["scaler"]


print("\n========== MODEL COEFFICIENT AUDIT ==========")

print("\nModel classes:", classifier.classes_)
print("Intercept:", classifier.intercept_[0])

coefficients = pd.DataFrame({
    "feature": feature_columns,
    "coefficient": classifier.coef_[0],
    "scaler_mean": scaler.mean_,
    "scaler_scale": scaler.scale_
})

coefficients["absolute_coefficient"] = (
    coefficients["coefficient"].abs()
)

coefficients = coefficients.sort_values(
    "absolute_coefficient",
    ascending=False
)

print("\nFeature coefficients:")
print(coefficients.to_string(index=False))

print("\n========== PREDICTION CONTRIBUTION ==========")

test_urls = [
    "https://www.google.com/",
    "https://www.wikipedia.org/",
    "http://secure-login-account-update.example.com/signin"
]

for url in test_urls:

    from backend.app.url_features import extract_url_features

    features = extract_url_features(url)

    X = pd.DataFrame(
        [[features[col] for col in feature_columns]],
        columns=feature_columns
    )

    scaled_values = scaler.transform(X)[0]

    contributions = (
        scaled_values * classifier.coef_[0]
    )

    print("\nURL:", url)
    print("Raw phishing decision score:",
          classifier.decision_function(X)[0])

    result = pd.DataFrame({
        "feature": feature_columns,
        "scaled_value": scaled_values,
        "contribution": contributions
    })

    result["absolute_contribution"] = (
        result["contribution"].abs()
    )

    print(
        result.sort_values(
            "absolute_contribution",
            ascending=False
        ).head(10).to_string(index=False)
    )