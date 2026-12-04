
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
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

TRAIN_PATH = ROOT / "dataset" / "processed" / "fake_job_train.csv"
MODEL_DIR = ROOT / "backend" / "models"
MODEL_PATH = MODEL_DIR / "fake_job_model.joblib"

print("=" * 60)
print("SCAMSHIELD AI - FAKE JOB MODEL TRAINING")
print("=" * 60)

# 1. Load training data only
df = pd.read_csv(TRAIN_PATH)

X = df.drop(columns=["fraudulent"])
y = df["fraudulent"].astype(int)

# 2. Split training data into train and validation
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n1. TRAINING DATA")
print("-" * 40)
print("Model training records:", len(X_train))
print("Validation records:", len(X_val))
print("Training fraud records:", int(y_train.sum()))
print("Validation fraud records:", int(y_val.sum()))

# 3. Define input columns
numeric_features = [
    "telecommuting",
    "has_company_logo",
    "has_questions"
]

# 4. Build text and numerical feature transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "text",
            TfidfVectorizer(
                max_features=30000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            ),
            "job_text"
        ),
        (
            "numeric",
            StandardScaler(with_mean=False),
            numeric_features
        )
    ]
)

# 5. Create ML pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)

# 6. Train model
print("\n2. TRAINING MODEL")
print("-" * 40)

model.fit(X_train, y_train)

print("Model training completed!")

# 7. Validation predictions
y_pred = model.predict(X_val)

classes = list(model.classes_)
positive_index = classes.index(1)

y_prob = model.predict_proba(X_val)[:, positive_index]

# 8. Evaluate validation performance
print("\n3. VALIDATION RESULTS")
print("-" * 40)

print(f"Accuracy:  {accuracy_score(y_val, y_pred):.4f}")
print(
    f"Precision: {precision_score(y_val, y_pred, zero_division=0):.4f}"
)
print(
    f"Recall:    {recall_score(y_val, y_pred, zero_division=0):.4f}"
)
print(f"F1 Score:  {f1_score(y_val, y_pred, zero_division=0):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_val, y_prob):.4f}")
print(f"PR-AUC:    {average_precision_score(y_val, y_prob):.4f}")

print("\n4. CONFUSION MATRIX")
print("-" * 40)
print(confusion_matrix(y_val, y_pred, labels=[0, 1]))

print("\n5. CLASSIFICATION REPORT")
print("-" * 40)
print(
    classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Fraudulent"],
        zero_division=0
    )
)

# 9. Save model package
MODEL_DIR.mkdir(parents=True, exist_ok=True)

package = {
    "model": model,
    "model_name": "TF-IDF + Logistic Regression",
    "positive_class": 1,
    "threshold": 0.5,
    "text_column": "job_text",
    "numeric_features": numeric_features
}

joblib.dump(package, MODEL_PATH)

print("\n6. MODEL SAVED")
print("-" * 40)
print(MODEL_PATH)

print("\n" + "=" * 60)
print("FAKE JOB MODEL TRAINING COMPLETED!")
print("=" * 60)
