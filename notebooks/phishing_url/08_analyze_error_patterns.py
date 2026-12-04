
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import confusion_matrix


# Project paths
ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "backend/models/phishing_url_model.joblib"
TEST_PATH = ROOT / "dataset/processed/phishing_test.csv"

OUTPUT_DIR = ROOT / "dataset/processed"


print("=" * 60)
print("SCAMSHIELD AI - ERROR PATTERN ANALYSIS")
print("=" * 60)


# Load model and dataset
package = joblib.load(MODEL_PATH)

model = package["model"]
features = package["feature_columns"]

df = pd.read_csv(TEST_PATH)

X = df[features]
y = df["is_phishing"].astype(int)

predictions = model.predict(X)


# Identify error groups
false_negative_mask = (y == 1) & (predictions == 0)
true_positive_mask = (y == 1) & (predictions == 1)

fn_features = X.loc[false_negative_mask]
tp_features = X.loc[true_positive_mask]


print("\nGroup sizes:")
print("False negatives:", len(fn_features))
print("True positives:", len(tp_features))


# Compare feature statistics
comparison = pd.DataFrame({
    "FN_mean": fn_features.mean(),
    "TP_mean": tp_features.mean(),
    "FN_median": fn_features.median(),
    "TP_median": tp_features.median()
})

comparison["mean_difference"] = (
    comparison["FN_mean"] - comparison["TP_mean"]
)

comparison["absolute_difference"] = (
    comparison["mean_difference"].abs()
)

comparison = comparison.sort_values(
    "absolute_difference",
    ascending=False
)

comparison_path = OUTPUT_DIR / "error_feature_comparison.csv"

comparison.to_csv(comparison_path)

print("\nTop 10 features with largest mean differences:")
print(comparison.head(10).round(4).to_string())


# Check hosting platforms among missed phishing domains
fn_domains = df.loc[false_negative_mask, "Domain"].astype(str).str.lower()

hosting_platforms = [
    "repl.co",
    "web.app",
    "run.app",
    "pages.dev",
    "netlify.app",
    "vercel.app",
    "github.io",
    "firebaseapp.com"
]

hosting_results = []

for platform in hosting_platforms:

    fn_count = fn_domains.str.endswith(platform).sum()

    hosting_results.append({
        "hosting_platform": platform,
        "false_negative_count": int(fn_count)
    })

hosting_df = pd.DataFrame(hosting_results)

hosting_df = hosting_df.sort_values(
    "false_negative_count",
    ascending=False
)

hosting_path = OUTPUT_DIR / "error_hosting_patterns.csv"

hosting_df.to_csv(hosting_path, index=False)

print("\nHosting platform patterns among false negatives:")
print(hosting_df.to_string(index=False))


print("\nReports saved:")
print(comparison_path)
print(hosting_path)

print("\nERROR PATTERN ANALYSIS COMPLETED!")
