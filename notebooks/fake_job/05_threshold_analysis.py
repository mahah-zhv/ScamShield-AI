
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "dataset" / "processed" / "fake_job_train.csv"
MODEL_PATH = ROOT / "backend" / "models" / "fake_job_model.joblib"

print("=" * 65)
print("SCAMSHIELD AI - FRAUD DETECTION THRESHOLD ANALYSIS")
print("=" * 65)

# Load the same training data and saved model
df = pd.read_csv(TRAIN_PATH)
package = joblib.load(MODEL_PATH)
model = package["model"]

X = df.drop(columns=["fraudulent"])
y = df["fraudulent"].astype(int)

# Reproduce the exact validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Get fraud probabilities
classes = list(model.classes_)
positive_index = classes.index(1)

probabilities = model.predict_proba(X_val)[:, positive_index]

results = []

# Evaluate different thresholds
thresholds = [round(x, 2) for x in
              [0.10, 0.15, 0.20, 0.25, 0.30,
               0.35, 0.40, 0.45, 0.50, 0.55,
               0.60, 0.65, 0.70, 0.75, 0.80,
               0.85, 0.90, 0.95]]

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    })

results_df = pd.DataFrame(results)

print("\n1. THRESHOLD COMPARISON")
print("-" * 65)
print(results_df.to_string(
    index=False,
    formatters={
        "precision": "{:.4f}".format,
        "recall": "{:.4f}".format,
        "f1_score": "{:.4f}".format
    }
))

# Find the best precision among thresholds
# that maintain at least 85% recall.
eligible = results_df[results_df["recall"] >= 0.85]

print("\n2. RECOMMENDED CANDIDATE")
print("-" * 65)

if not eligible.empty:
    best = eligible.sort_values(
        ["precision", "f1_score"],
        ascending=False
    ).iloc[0]

    print("Threshold:", best["threshold"])
    print(f"Precision: {best['precision']:.4f}")
    print(f"Recall: {best['recall']:.4f}")
    print(f"F1 Score: {best['f1_score']:.4f}")
    print("False positives:", int(best["false_positives"]))
    print("False negatives:", int(best["false_negatives"]))
else:
    print("No threshold achieved the required recall.")

# Save threshold analysis
output_path = (
    ROOT / "dataset" / "processed"
    / "fake_job_threshold_analysis.csv"
)

results_df.to_csv(output_path, index=False)

print("\nSaved analysis:", output_path)

print("\n" + "=" * 65)
print("THRESHOLD ANALYSIS COMPLETED!")
print("=" * 65)
