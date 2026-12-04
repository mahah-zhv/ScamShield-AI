
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "backend" / "models" / "phishing_url_model.joblib"

print("Checking Phishing URL model package...")

package = joblib.load(MODEL_PATH)

print("\nModel name:", package["model_name"])
print("Positive class:", package["positive_class"])
print("Feature count:", len(package["feature_columns"]))
print("Feature columns:")

for column in package["feature_columns"]:
    print("-", column)

print("\nModel classes:", package["model"].classes_)
print("\nModel package verification successful!")
