
from pathlib import Path
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT / "dataset" / "processed" / "fake_job_test.csv"
MODEL_PATH = ROOT / "backend" / "models" / "fake_job_model.joblib"

THRESHOLD = 0.65

print("=" * 60)
print("SCAMSHIELD AI - FINAL FAKE JOB MODEL EVALUATION")
print("=" * 60)

# Load saved model and untouched test dataset
package = joblib.load(MODEL_PATH)
model = package["model"]
df = pd.read_csv(TEST_PATH)

X_test = df.drop(columns=["fraudulent"])
y_test = df["fraudulent"].astype(int)

# Predict fraud probabilities
classes = list(model.classes_)
positive_index = classes.index(1)

probabilities = model.predict_proba(X_test)[:, positive_index]

# Apply validation-selected threshold
y_pred = (probabilities >= THRESHOLD).astype(int)

# Evaluation
print("\n1. FINAL TEST METRICS")
print("-" * 40)
print("Threshold:", THRESHOLD)
print("Test records:", len(y_test))
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred, zero_division=0):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, probabilities):.4f}")
print(f"PR-AUC:    {average_precision_score(y_test, probabilities):.4f}")

print("\n2. CONFUSION MATRIX")
print("-" * 40)
tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

print([[tn, fp], [fn, tp]])
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\n3. CLASSIFICATION REPORT")
print("-" * 40)
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Fraudulent"],
        zero_division=0
    )
)

print("\n" + "=" * 60)
print("FINAL TEST EVALUATION COMPLETED!")
print("=" * 60)
