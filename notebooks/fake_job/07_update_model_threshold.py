
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "backend" / "models" / "fake_job_model.joblib"

print("Updating Fake Job Detection threshold...")

package = joblib.load(MODEL_PATH)

package["threshold"] = 0.65

joblib.dump(package, MODEL_PATH)

# Verify saved threshold
updated_package = joblib.load(MODEL_PATH)

print("Model:", updated_package["model_name"])
print("Selected threshold:", updated_package["threshold"])
print("Model package updated successfully!")
