
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset/processed/phishing_url_features.csv"

df = pd.read_csv(DATA_PATH)

df["domain_lower"] = df["Domain"].astype(str).str.lower()

platforms = [
    "repl.co",
    "web.app",
    "run.app",
    "pages.dev",
    "netlify.app",
    "vercel.app",
    "github.io",
    "firebaseapp.com"
]

results = []

for platform in platforms:

    mask = (
        df["domain_lower"].str.endswith("." + platform)
        | (df["domain_lower"] == platform)
    )

    subset = df[mask]

    results.append({
        "platform": platform,
        "total": len(subset),
        "legitimate": int((subset["is_phishing"] == 0).sum()),
        "phishing": int((subset["is_phishing"] == 1).sum())
    })

result = pd.DataFrame(results)

print("\nFULL DATASET HOSTING BIAS AUDIT")
print("=" * 65)
print(result.to_string(index=False))

output = ROOT / "dataset/processed/full_dataset_bias_audit.csv"
result.to_csv(output, index=False)

print("\nReport saved:", output)
