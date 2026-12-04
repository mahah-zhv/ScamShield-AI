
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "phishing_train.csv"
)

TEST_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "phishing_test.csv"
)

MODEL_DIR = PROJECT_ROOT / "backend" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "phishing_url_model.joblib"

# GitHub report image directory
IMAGE_DIR = PROJECT_ROOT / "docs" / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FEATURE COLUMNS
# --------------------------------------------------

FEATURE_COLUMNS = [
    "url_length",
    "domain_length",
    "is_https",
    "is_ip_address",
    "digit_count",
    "letter_count",
    "dot_count",
    "hyphen_count",
    "at_count",
    "question_mark_count",
    "ampersand_count",
    "equal_count",
    "percent_count",
    "slash_count",
    "subdomain_label_count",
    "path_length",
    "query_length",
    "query_parameter_count"
]


print("=" * 60)
print("SCAMSHIELD AI - PHISHING URL MODEL TRAINING")
print("=" * 60)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)


# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

for column in FEATURE_COLUMNS + ["is_phishing"]:
    if column not in train_df.columns:
        raise ValueError(f"Missing training column: {column}")

    if column not in test_df.columns:
        raise ValueError(f"Missing testing column: {column}")

if train_df[FEATURE_COLUMNS].isnull().any().any():
    raise ValueError("Missing values in training features.")

if test_df[FEATURE_COLUMNS].isnull().any().any():
    raise ValueError("Missing values in testing features.")


# --------------------------------------------------
# SEPARATE FEATURES AND LABELS
# --------------------------------------------------

X_train = train_df[FEATURE_COLUMNS]
y_train = train_df["is_phishing"]

X_test = test_df[FEATURE_COLUMNS]
y_test = test_df["is_phishing"]


# --------------------------------------------------
# BUILD MODEL PIPELINE
# --------------------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),

    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

print("\nPredicting test dataset...")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
avg_precision = average_precision_score(y_test, y_prob)

print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

print(f"\nAccuracy: {accuracy * 100:.2f}%")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"Average Precision (PR-AUC): {avg_precision:.4f}")


# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------

report_text = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Legitimate", "Phishing"],
    zero_division=0
)

print("\nClassification Report:")
print(report_text)


report_dict = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Legitimate", "Phishing"],
    output_dict=True,
    zero_division=0
)


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)


# --------------------------------------------------
# SAVE CONFUSION MATRIX IMAGE
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Phishing"]
)

display.plot(
    ax=ax,
    values_format="d",
    colorbar=False
)

ax.set_title(
    "ScamShield AI - Phishing URL Confusion Matrix",
    fontsize=14,
    pad=15
)

plt.tight_layout()

confusion_path = IMAGE_DIR / "phishing_confusion_matrix.png"

plt.savefig(
    confusion_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix image saved:", confusion_path)


# --------------------------------------------------
# SAVE CLASSIFICATION REPORT IMAGE
# --------------------------------------------------

report_df = pd.DataFrame(report_dict).transpose()

selected_rows = [
    "Legitimate",
    "Phishing",
    "macro avg",
    "weighted avg"
]

report_df = report_df.loc[selected_rows]

# Format values for display
display_df = report_df.copy()

for column in ["precision", "recall", "f1-score"]:
    display_df[column] = display_df[column].map(
        lambda value: f"{value:.3f}"
    )

display_df["support"] = display_df["support"].map(
    lambda value: f"{int(value):,}"
)

fig, ax = plt.subplots(figsize=(10, 4))

ax.axis("off")

table = ax.table(
    cellText=display_df.values,
    rowLabels=display_df.index,
    colLabels=display_df.columns,
    cellLoc="center",
    rowLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 2.0)

ax.set_title(
    "ScamShield AI - Phishing URL Classification Report",
    fontsize=14,
    pad=25
)

plt.tight_layout()

report_path = IMAGE_DIR / "phishing_classification_report.png"

plt.savefig(
    report_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Classification report image saved:", report_path)


# --------------------------------------------------
# SAVE TRAINED MODEL
# --------------------------------------------------

model_package = {
    "model": model,
    "feature_columns": FEATURE_COLUMNS,
    "model_name": "Logistic Regression",
    "positive_class": "Phishing"
}

joblib.dump(model_package, MODEL_PATH)

print("\nModel saved:", MODEL_PATH)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING AND EVALUATION COMPLETED")
print("=" * 60)

print("\nGenerated GitHub images:")
print(confusion_path)
print(report_path)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(avg_precision, 4))

print("\nSCAMSHIELD AI URL MODEL READY!")
