
from pathlib import Path
import sys
import pandas as pd

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

# Import feature extraction function
from backend.app.url_features import extract_url_features


# Dataset path
DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "phishing_url"
    / "raw"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

# Output directory
OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "phishing_url_features.csv"


print("=" * 60)
print("SCAMSHIELD AI - FULL URL FEATURE GENERATION")
print("=" * 60)


# Load dataset
print("\nLoading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Original dataset shape:", df.shape)


# Remove duplicate URLs
df = df.drop_duplicates(subset=["URL"]).copy()

print("After removing duplicate URLs:", df.shape)


# Convert labels:
# Original 0 = phishing
# Original 1 = legitimate
# New 1 = phishing
# New 0 = legitimate

df["is_phishing"] = (df["label"] == 0).astype(int)


# Keep only required columns
prepared_df = df[["URL", "Domain", "is_phishing"]].copy()


print("\nStarting URL feature extraction...")
print("Total URLs:", len(prepared_df))


# Extract features safely
feature_records = []
failed_count = 0

for index, url in enumerate(prepared_df["URL"], start=1):

    try:
        features = extract_url_features(str(url))
        feature_records.append(features)

    except (ValueError, TypeError) as error:
        failed_count += 1

        # Keep the row aligned; missing features will be handled later
        feature_records.append({})

    # Progress update every 25000 URLs
    if index % 25000 == 0:
        print(f"Processed {index} URLs...")


# Convert extracted features into DataFrame
features_df = pd.DataFrame(feature_records)


# Combine original columns and extracted features
final_df = pd.concat(
    [
        prepared_df.reset_index(drop=True),
        features_df.reset_index(drop=True)
    ],
    axis=1
)


# Report extraction results
print("\n" + "=" * 60)
print("FEATURE EXTRACTION SUMMARY")
print("=" * 60)

print("Total URLs:", len(final_df))
print("Successful extractions:", len(final_df) - failed_count)
print("Failed extractions:", failed_count)

print("\nFinal dataset shape:", final_df.shape)

print("\nFeature columns:")
print(features_df.columns.tolist())

print("\nMissing values:")
print(final_df.isnull().sum())

print("\nLabel distribution:")
print(final_df["is_phishing"].value_counts())


# Save processed dataset
final_df.to_csv(OUTPUT_PATH, index=False)

print("\nProcessed dataset saved successfully!")
print("Output file:", OUTPUT_PATH)

print("\n" + "=" * 60)
print("URL FEATURE GENERATION COMPLETED")
print("=" * 60)
