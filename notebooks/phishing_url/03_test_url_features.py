
from pathlib import Path
import sys

# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add project root to Python path
sys.path.insert(0, str(PROJECT_ROOT))

# Import URL feature extraction function
from backend.app.url_features import extract_url_features


# Test URLs
test_urls = [
    "https://www.google.com",
    "http://secure-login-example.com/account/verify?id=12345",
    "http://192.168.1.1/login",
    "https://example.com@phishing-site.com/login",
    "https://example.com",
    "http://paypal-security-update.com/verify/account",
    "https://www.amazon.in",
    "http://free-gift-claim.com/winner?id=98765"
]


print("=" * 60)
print("       SCAMSHIELD AI - URL FEATURE EXTRACTION")
print("=" * 60)


# Extract features from each URL
for index, url in enumerate(test_urls, start=1):

    print(f"\nTEST URL {index}")
    print("-" * 60)

    print("URL:", url)

    try:
        features = extract_url_features(url)

        print("\nExtracted Features:")

        for feature, value in features.items():
            print(f"{feature}: {value}")

    except ValueError as error:
        print("Invalid URL:", error)

    except Exception as error:
        print("Unexpected error:", error)


print("\n" + "=" * 60)
print("URL FEATURE EXTRACTION TEST COMPLETED")
print("=" * 60)
