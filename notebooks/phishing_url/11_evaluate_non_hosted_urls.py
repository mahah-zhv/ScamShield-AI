
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "backend/models/phishing_url_model.joblib"
TEST_PATH = ROOT / "dataset/processed/phishing_test.csv"

platforms = [
    "repl.co",
    "web.app",
    "run.app",
    "pages.dev",
    "netlify.app",
    "vercel.app",
    "github.io",
    "firebaseapp.com"
]


print("=" * 60)
print("SCAMSHIELD AI - HOSTING BIAS IMPACT EVALUATION")
print("=" * 60)


# Load model and test data
package = joblib.load(MODEL_PATH)
model = package["model"]
features = package["feature_columns"]

df = pd.read_csv(TEST_PATH)

domains = df["Domain"].astype(str).str.lower()

# Identify hosting platform records
hosted_mask = pd.Series(False, index=df.index)

for platform in platforms:
    hosted_mask |= (
        domains.eq(platform)
        | domains.str.endswith("." + platform)
    )

non_hosted_mask = ~hosted_mask


def evaluate_subset(name, subset):

    if len(subset) == 0:
        print(f"\n{name}: No records available.")
        return

    X = subset[features]
    y = subset["is_phishing"].astype(int)

    predictions = model.predict(X)

    print(f"\n{name}")
    print("-" * 50)
    print("Records:", len(subset))
    print(f"Accuracy:  {accuracy_score(y, predictions):.4f}")
    print(
        "Precision: "
        f"{precision_score(y, predictions, zero_division=0):.4f}"
    )
    print(
        "Recall:    "
        f"{recall_score(y, predictions, zero_division=0):.4f}"
    )
    print(
        "F1 Score:  "
        f"{f1_score(y, predictions, zero_division=0):.4f}"
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    print("Actual class counts:")
    print(y.value_counts().sort_index().to_dict())


# Evaluate both groups
evaluate_subset("HOSTING PLATFORM URLS", df[hosted_mask])

evaluate_subset("NON-HOSTING PLATFORM URLS", df[non_hosted_mask])

print("\nHOSTED RECORDS:", int(hosted_mask.sum()))
print("NON-HOSTED RECORDS:", int(non_hosted_mask.sum()))

print("\nEVALUATION COMPLETED!")
