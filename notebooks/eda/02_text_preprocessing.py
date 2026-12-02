
from pathlib import Path
import re

# ==========================================
# 1. PROJECT PATH CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "SMSSpamCollection"
)


# ==========================================
# 2. LOAD THE SMS DATASET
# ==========================================

messages = []

with open(DATASET_PATH, "r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        line = line.rstrip("\r\n")

        # Split only at the first tab
        label, separator, message = line.partition("\t")

        if not separator or label not in ("ham", "spam"):
            print(f"Invalid record at line: {line_number}")
            continue

        messages.append({
            "label": label,
            "message": message
        })


# ==========================================
# 3. TEXT PREPROCESSING FUNCTION
# ==========================================

def clean_text(text):

    # Convert text into lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z0-9\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# 4. PREPROCESS ALL MESSAGES
# ==========================================

processed_messages = []

for item in messages:

    original_message = item["message"]

    cleaned_message = clean_text(original_message)

    processed_messages.append({
        "label": item["label"],
        "original_message": original_message,
        "cleaned_message": cleaned_message
    })


# ==========================================
# 5. DATASET SUMMARY
# ==========================================

total_messages = len(processed_messages)

ham_count = sum(
    1 for item in processed_messages
    if item["label"] == "ham"
)

spam_count = sum(
    1 for item in processed_messages
    if item["label"] == "spam"
)

missing_count = sum(
    1 for item in processed_messages
    if not item["original_message"].strip()
)


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("=" * 50)
print("SCAMSHIELD AI - TEXT PREPROCESSING")
print("=" * 50)

print("\nDataset Summary")
print("-" * 30)

print("Total messages loaded:", len(messages))
print("Total messages processed:", total_messages)

print("\nClass Distribution")
print("-" * 30)

print("Ham (Legitimate):", ham_count)
print("Spam:", spam_count)

print("\nMissing Values")
print("-" * 30)

print("Missing messages:", missing_count)


# ==========================================
# 7. DISPLAY SAMPLE MESSAGES
# ==========================================

print("\nOriginal vs Cleaned Messages")
print("-" * 50)

for index, item in enumerate(processed_messages[:5], start=1):

    print(f"\nMessage {index}")
    print("Label   :", item["label"])
    print("Original:", item["original_message"])
    print("Cleaned :", item["cleaned_message"])


# ==========================================
# 8. FINAL VALIDATION
# ==========================================

print("\n" + "=" * 50)

if total_messages == 5574 and ham_count + spam_count == 5574:
    print("SUCCESS: All 5,574 messages processed!")
else:
    print("WARNING: Dataset count needs investigation.")

print("Text preprocessing completed!")
print("=" * 50)
