
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT / "dataset" / "fake_job" / "raw"
    / "fake_job_postings.csv"
)

print("=" * 60)
print("SCAMSHIELD AI - FAKE JOB DATASET EXPLORATION")
print("=" * 60)

# Check dataset
if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

# Load dataset
df = pd.read_csv(DATASET_PATH)

# 1. Dataset dimensions
print("\n1. DATASET SHAPE")
print("-" * 40)
print(f"Total rows: {df.shape[0]}")
print(f"Total columns: {df.shape[1]}")

# 2. Column names
print("\n2. COLUMN NAMES")
print("-" * 40)
for column in df.columns:
    print(column)

# 3. Data types
print("\n3. DATA TYPES")
print("-" * 40)
print(df.dtypes)

# 4. Missing values
print("\n4. MISSING VALUES")
print("-" * 40)
missing = df.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))

# 5. Duplicate records
print("\n5. DUPLICATE RECORDS")
print("-" * 40)
print("Duplicates:", df.duplicated().sum())

# 6. Target distribution
print("\n6. FRAUDULENT JOB DISTRIBUTION")
print("-" * 40)

counts = df["fraudulent"].value_counts().sort_index()
percentages = df["fraudulent"].value_counts(
    normalize=True
).sort_index() * 100

for label in counts.index:
    name = "Fraudulent" if label == 1 else "Legitimate"
    print(
        f"{name}: {counts[label]} "
        f"({percentages[label]:.2f}%)"
    )

# 7. Text column statistics
print("\n7. TEXT COLUMN ANALYSIS")
print("-" * 40)

text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

for column in text_columns:
    if column in df.columns:
        lengths = df[column].fillna("").astype(str).str.len()
        print(
            f"{column}: "
            f"Average length = {lengths.mean():.2f}, "
            f"Empty values = {(lengths == 0).sum()}"
        )

# 8. Sample records
print("\n8. SAMPLE JOB POSTINGS")
print("-" * 40)

for _, row in df.head(3).iterrows():
    print("\nTitle:", row["title"])
    print("Fraudulent:", row["fraudulent"])
    print("Description:", str(row["description"])[:250])

print("\n" + "=" * 60)
print("DATASET EXPLORATION COMPLETED!")
print("=" * 60)
