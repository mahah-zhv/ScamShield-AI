
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "phishing_url"
    / "raw"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("Dataset loaded:", df.shape)

# Remove exact duplicate URLs
df = df.drop_duplicates(subset=["URL"]).copy()

print("After removing duplicate URLs:", df.shape)

# Convert labels:
# Original 0 = Phishing
# Original 1 = Legitimate
# New 1 = Phishing
# New 0 = Legitimate

df["is_phishing"] = (df["label"] == 0).astype(int)

print("\nNew label distribution:")
print(df["is_phishing"].value_counts())

print("\nLabel percentages:")
print(
    (df["is_phishing"].value_counts(normalize=True) * 100)
    .round(2)
)

# Keep only the URL and target for the first URL-only experiment
prepared_df = df[["URL", "Domain", "is_phishing"]].copy()

print("\nPrepared dataset preview:")
print(prepared_df.head())

print("\nMissing values:")
print(prepared_df.isnull().sum())

print("\nUnique URLs:", prepared_df["URL"].nunique())
print("Unique domains:", prepared_df["Domain"].nunique())

print("\nDataset preparation completed successfully!")
