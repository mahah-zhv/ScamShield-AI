
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = ROOT / "dataset/processed/phishing_test.csv"

df = pd.read_csv(TEST_PATH)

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

    # Match exact hosting suffix or its subdomains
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

result_df = pd.DataFrame(results)

print("\nHOSTING PLATFORM DISTRIBUTION")
print("=" * 65)
print(result_df.to_string(index=False))

output = ROOT / "dataset/processed/hosting_distribution.csv"
result_df.to_csv(output, index=False)

print("\nReport saved:", output)
