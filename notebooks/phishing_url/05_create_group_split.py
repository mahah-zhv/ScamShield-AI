
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "phishing_url_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "dataset" / "processed"

TRAIN_PATH = OUTPUT_DIR / "phishing_train.csv"
TEST_PATH = OUTPUT_DIR / "phishing_test.csv"


print("=" * 60)
print("SCAMSHIELD AI - DOMAIN GROUP TRAIN TEST SPLIT")
print("=" * 60)


# Load processed dataset
df = pd.read_csv(INPUT_PATH)

print("\nDataset shape:", df.shape)


# Check required columns
required_columns = ["URL", "Domain", "is_phishing"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")


# Check missing domains
if df["Domain"].isnull().any():
    raise ValueError("Missing domain values found. Cannot group split safely.")


# Use exact dataset Domain values as groups
groups = df["Domain"].astype(str).str.lower().str.strip()

# Create domain-based split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(df, df["is_phishing"], groups=groups)
)

train_df = df.iloc[train_indices].copy()
test_df = df.iloc[test_indices].copy()


# Verify that no exact domain appears in both sets
train_domains = set(groups.iloc[train_indices])
test_domains = set(groups.iloc[test_indices])

shared_domains = train_domains.intersection(test_domains)


# Print split statistics
print("\nTRAINING DATA")
print("-" * 40)
print("Rows:", len(train_df))
print("Unique domains:", train_domains.__len__())
print("Label distribution:")
print(train_df["is_phishing"].value_counts())
print("Label percentages:")
print(
    (train_df["is_phishing"].value_counts(normalize=True) * 100)
    .round(2)
)


print("\nTESTING DATA")
print("-" * 40)
print("Rows:", len(test_df))
print("Unique domains:", test_domains.__len__())
print("Label distribution:")
print(test_df["is_phishing"].value_counts())
print("Label percentages:")
print(
    (test_df["is_phishing"].value_counts(normalize=True) * 100)
    .round(2)
)


print("\nDOMAIN LEAKAGE CHECK")
print("-" * 40)
print("Shared domains:", len(shared_domains))

if len(shared_domains) == 0:
    print("SUCCESS: No exact domains shared between train and test.")
else:
    print("WARNING: Shared domains found!")


# Save datasets
train_df.to_csv(TRAIN_PATH, index=False)
test_df.to_csv(TEST_PATH, index=False)

print("\nSaved training data:", TRAIN_PATH)
print("Saved testing data:", TEST_PATH)

print("\n" + "=" * 60)
print("GROUP SPLIT COMPLETED")
print("=" * 60)
