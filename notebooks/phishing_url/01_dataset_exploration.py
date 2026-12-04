
from pathlib import Path
import pandas as pd

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset file path
DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "phishing_url"
    / "raw"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

# Check whether the file exists
if not DATASET_PATH.exists():
    print("Dataset file not found!")
else:
    df = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nLabel Distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nLabel Percentages:")
    print(
        (df["label"].value_counts(normalize=True) * 100)
        .round(2)
    )

    print("\nLabel Meaning:")
    print("0 = Phishing URL")
    print("1 = Legitimate URL")

# Feature analysis

print("\nColumn Data Types:")
print(df.dtypes)

print("\nURL-related features:")
url_features = [
    "URL",
    "URLLength",
    "Domain",
    "DomainLength",
    "IsDomainIP",
    "TLD",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "NoOfDegitsInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "IsHTTPS",
]

print(df[url_features].head())

print("\nUnique label values:")
print(df["label"].unique())

# Step 4: URL Feature Statistics

candidate_features = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS"
]

print("\nURL Feature Statistical Summary:")
print(df[candidate_features].describe().round(2))

print("\nPhishing vs Legitimate URL Feature Averages:")
print(
    df.groupby("label")[candidate_features]
    .mean()
    .round(2)
)

# Step 5: Display all URL feature statistics

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\nComplete Feature Averages by Label:")

feature_means = df.groupby("label")[candidate_features].mean()

print(feature_means.round(3).to_string())

print("\nFeature Median Values by Label:")

feature_medians = df.groupby("label")[candidate_features].median()

print(feature_medians.round(3).to_string())

# Step 6: Validate features calculated from raw URLs

import re

# Recalculate selected features directly from URL strings
df["Calculated_URLLength"] = df["URL"].str.len()

df["Calculated_IsHTTPS"] = (
    df["URL"].str.lower().str.startswith("https://").astype(int)
)

df["Calculated_Letters"] = df["URL"].apply(
    lambda url: sum(char.isalpha() for char in url)
)

df["Calculated_Digits"] = df["URL"].apply(
    lambda url: sum(char.isdigit() for char in url)
)

df["Calculated_QuestionMarks"] = df["URL"].str.count(r"\?")

df["Calculated_Ampersands"] = df["URL"].str.count("&")

# Compare calculated values with dataset values
comparisons = {
    "URLLength": "Calculated_URLLength",
    "IsHTTPS": "Calculated_IsHTTPS",
    "NoOfLettersInURL": "Calculated_Letters",
    "NoOfDegitsInURL": "Calculated_Digits",
    "NoOfQMarkInURL": "Calculated_QuestionMarks",
    "NoOfAmpersandInURL": "Calculated_Ampersands"
}

print("\nURL Feature Validation Results:")

for original, calculated in comparisons.items():
    matches = (df[original] == df[calculated]).sum()
    percentage = (matches / len(df)) * 100

    print(f"\nFeature: {original}")
    print(f"Matching records: {matches}")
    print(f"Match percentage: {percentage:.2f}%")

# Step 7: Inspect feature mismatches

print("\n--- URL LENGTH MISMATCH EXAMPLES ---")

length_mismatch = df[
    df["URLLength"] != df["Calculated_URLLength"]
]

print(
    length_mismatch[
        ["URL", "URLLength", "Calculated_URLLength"]
    ].head(10).to_string(index=False)
)

print("\n--- LETTER COUNT MISMATCH EXAMPLES ---")

letter_mismatch = df[
    df["NoOfLettersInURL"] != df["Calculated_Letters"]
]

print(
    letter_mismatch[
        ["URL", "NoOfLettersInURL", "Calculated_Letters"]
    ].head(10).to_string(index=False)
)

print("\n--- HTTPS MISMATCH EXAMPLES ---")

https_mismatch = df[
    df["IsHTTPS"] != df["Calculated_IsHTTPS"]
]

print(
    https_mismatch[
        ["URL", "IsHTTPS", "Calculated_IsHTTPS"]
    ].head(10).to_string(index=False)
)

print("\n--- DIGIT COUNT MISMATCH EXAMPLES ---")

digit_mismatch = df[
    df["NoOfDegitsInURL"] != df["Calculated_Digits"]
]

print(
    digit_mismatch[
        ["URL", "NoOfDegitsInURL", "Calculated_Digits"]
    ].head(10).to_string(index=False)
)

# Step 8: Investigate dataset feature calculation rules

print("\n--- URL LENGTH DIFFERENCE ---")

df["URLLength_Difference"] = (
    df["URLLength"] - df["Calculated_URLLength"]
)

print(df["URLLength_Difference"].value_counts().head(10))

print("\n--- DIGIT COUNT DIFFERENCE ---")

df["Digit_Difference"] = (
    df["NoOfDegitsInURL"] - df["Calculated_Digits"]
)

print(df["Digit_Difference"].value_counts().head(10))

print("\n--- LETTER COUNT INVESTIGATION ---")

df["Calculated_Domain_Letters"] = df["Domain"].apply(
    lambda value: sum(char.isalpha() for char in value)
)

letter_comparison = df[
    ["URL", "Domain", "NoOfLettersInURL",
     "Calculated_Letters", "Calculated_Domain_Letters"]
].head(10)

print(letter_comparison.to_string(index=False))

print("\n--- EXACT URL LENGTH MATCH EXAMPLES ---")

print(
    df.loc[
        df["URLLength"] == df["Calculated_URLLength"],
        ["URL", "URLLength", "Calculated_URLLength"]
    ].head(5).to_string(index=False)
)

print("\n--- URL REPRESENTATION ---")

for url in df["URL"].head(5):
    print(repr(url), "Length:", len(url))

# Step 9: Domain distribution and duplicate analysis

print("\n--- DOMAIN ANALYSIS ---")

print("Total URLs:", len(df))

print("Unique domains:", df["Domain"].nunique())

print(
    "Domains appearing more than once:",
    (df["Domain"].value_counts() > 1).sum()
)

print("\n--- TOP 10 REPEATED DOMAINS ---")

print(
    df["Domain"].value_counts().head(10).to_string()
)

print("\n--- DOMAINS WITH BOTH LABELS ---")

domain_label_counts = (
    df.groupby("Domain")["label"].nunique()
)

mixed_domains = domain_label_counts[
    domain_label_counts > 1
]

print("Domains with both phishing and legitimate labels:",
      len(mixed_domains))

print("\n--- EXACT URL DUPLICATES ---")

print("Duplicate URLs:", df["URL"].duplicated().sum())

print("\n--- DOMAIN LABEL DISTRIBUTION ---")

print(
    df.groupby("label")["Domain"].nunique().to_string()
)

# Step 10: Investigate duplicate URLs and domain labels

print("\n--- DUPLICATE URL LABEL ANALYSIS ---")

duplicate_urls = df[
    df["URL"].duplicated(keep=False)
].sort_values("URL")

print("Total rows belonging to duplicate URLs:",
      len(duplicate_urls))

print("Unique duplicate URLs:",
      duplicate_urls["URL"].nunique())

print("\nDuplicate URLs with conflicting labels:")

duplicate_label_counts = (
    duplicate_urls.groupby("URL")["label"].nunique()
)

conflicting_urls = duplicate_label_counts[
    duplicate_label_counts > 1
]

print("Conflicting duplicate URLs:", len(conflicting_urls))

if len(conflicting_urls) > 0:
    print(
        duplicate_urls[
            duplicate_urls["URL"].isin(conflicting_urls.index)
        ][["URL", "label"]].head(20).to_string(index=False)
    )

print("\n--- DOMAIN LABEL COUNTS ---")

domain_summary = (
    df.groupby("Domain")
    .agg(
        total_urls=("URL", "count"),
        unique_labels=("label", "nunique")
    )
)

print("\nDomain group size distribution:")

print(
    domain_summary["total_urls"]
    .value_counts()
    .sort_index()
    .head(15)
    .to_string()
)

print("\nLargest domains:")

print(
    domain_summary.sort_values(
        "total_urls", ascending=False
    ).head(10).to_string()
)
