from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "dataset" / "processed" / "phishing_train.csv"
TEST_PATH = ROOT / "dataset" / "processed" / "phishing_test.csv"

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

features = [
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

print("\n========== TRAINING LABEL DISTRIBUTION ==========")
print(train_df["is_phishing"].value_counts().sort_index())
print("\n0 = Legitimate | 1 = Phishing")

print("\n========== FEATURE AVERAGES BY CLASS ==========")

selected_features = [
    "slash_count",
    "digit_count",
    "is_https",
    "letter_count",
    "domain_length",
    "url_length"
]

print(
    train_df.groupby("is_phishing")[selected_features]
    .mean()
    .round(3)
    .to_string()
)

# Google URL feature pattern
google_features = {
    "url_length": 23,
    "domain_length": 14,
    "is_https": 1,
    "is_ip_address": 0,
    "digit_count": 0,
    "letter_count": 17,
    "dot_count": 2,
    "hyphen_count": 0,
    "at_count": 0,
    "question_mark_count": 0,
    "ampersand_count": 0,
    "equal_count": 0,
    "percent_count": 0,
    "slash_count": 3,
    "subdomain_label_count": 1,
    "path_length": 1,
    "query_length": 0,
    "query_parameter_count": 0
}

print("\n========== GOOGLE-LIKE FEATURE PATTERN ==========")

for name, df in [("Training", train_df), ("Testing", test_df)]:
    matches = df[features].eq(google_features).all(axis=1)
    print(f"\n{name} exact matches:", matches.sum())

    if matches.any():
        print(
            "Labels:",
            df.loc[matches, "is_phishing"].value_counts().to_dict()
        )

print("\n========== TEST LABEL DISTRIBUTION ==========")
print(test_df["is_phishing"].value_counts().sort_index())

print("\nTraining distribution check completed!")