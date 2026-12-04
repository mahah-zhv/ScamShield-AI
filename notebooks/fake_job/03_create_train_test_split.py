
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "dataset" / "processed"
    / "fake_job_processed.csv"
)

OUTPUT_DIR = ROOT / "dataset" / "processed"

print("=" * 60)
print("SCAMSHIELD AI - FAKE JOB TRAIN TEST SPLIT")
print("=" * 60)

# Load processed dataset
df = pd.read_csv(INPUT_PATH)

# Separate features and target
X = df.drop(columns=["fraudulent", "job_id"])
y = df["fraudulent"]

# Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Combine features and labels
train_df = X_train.copy()
train_df["fraudulent"] = y_train

test_df = X_test.copy()
test_df["fraudulent"] = y_test

# Save datasets
train_path = OUTPUT_DIR / "fake_job_train.csv"
test_path = OUTPUT_DIR / "fake_job_test.csv"

train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)

print("\n1. DATASET SPLIT")
print("-" * 40)
print("Original records:", len(df))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\n2. TRAINING CLASS DISTRIBUTION")
print("-" * 40)
print(y_train.value_counts().sort_index())
print("\nTraining fraud percentage:")
print(f"{y_train.mean() * 100:.2f}%")

print("\n3. TESTING CLASS DISTRIBUTION")
print("-" * 40)
print(y_test.value_counts().sort_index())
print("\nTesting fraud percentage:")
print(f"{y_test.mean() * 100:.2f}%")

print("\n4. SAVED FILES")
print(train_path)
print(test_path)

print("\n" + "=" * 60)
print("TRAIN TEST SPLIT COMPLETED!")
print("=" * 60)
