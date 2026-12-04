
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "phishing_url_model.joblib"
TEST_PATH = PROJECT_ROOT / "dataset" / "processed" / "phishing_test.csv"

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "false_negative_analysis.csv"


print("=" * 60)
print("SCAMSHIELD AI - FALSE NEGATIVE ANALYSIS")
print("=" * 60)


# 1. Load trained model package
print("\nLoading trained model...")

package = joblib.load(MODEL_PATH)

model = package["model"]
feature_columns = package["feature_columns"]
positive_class = package["positive_class"]


# 2. Load test dataset
print("Loading test dataset...")

df = pd.read_csv(TEST_PATH)

X_test = df[feature_columns]
y_test = df["is_phishing"].astype(int)


# 3. Generate predictions
print("Generating predictions...")

y_pred = model.predict(X_test)

classes = list(model.classes_)

# Dataset mapping: 0 = Legitimate, 1 = Phishing
positive_label = 1

positive_index = classes.index(positive_label)

probabilities = model.predict_proba(X_test)[:, positive_index]


# 4. Calculate evaluation metrics
print("\n" + "=" * 60)
print("TEST PERFORMANCE")
print("=" * 60)

print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Phishing"]
    )
)


# 5. Identify false negatives and false positives
results = df[["URL", "Domain"]].copy()

results["actual_label"] = y_test.values
results["predicted_label"] = y_pred
results["phishing_probability"] = probabilities

false_negatives = results[
    (results["actual_label"] == 1) &
    (results["predicted_label"] == 0)
].copy()

false_positives = results[
    (results["actual_label"] == 0) &
    (results["predicted_label"] == 1)
].copy()


# 6. Sort missed phishing URLs by probability
false_negatives = false_negatives.sort_values(
    "phishing_probability",
    ascending=False
)

false_negatives.to_csv(OUTPUT_PATH, index=False)


# 7. Display analysis summary
print("\n" + "=" * 60)
print("ERROR ANALYSIS SUMMARY")
print("=" * 60)

print(f"Total test URLs: {len(results):,}")
print(f"False negatives: {len(false_negatives):,}")
print(f"False positives: {len(false_positives):,}")

if not false_negatives.empty:
    print("\nMissed phishing URLs - probability summary:")
    print(
        false_negatives["phishing_probability"].describe().round(4)
    )

    print("\nTop 10 missed phishing URL records:")
    print(
        false_negatives[
            ["Domain", "phishing_probability"]
        ].head(10).to_string(index=False)
    )

print(f"\nDetailed local report saved: {OUTPUT_PATH}")
print("\nFALSE NEGATIVE ANALYSIS COMPLETED!")
