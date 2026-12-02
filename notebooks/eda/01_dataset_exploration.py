
from pathlib import Path
import csv

# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset file path
DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "SMSSpamCollection"

# Load the SMS dataset
messages = []

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    reader = csv.reader(file, delimiter="\t")

    for row in reader:
        if len(row) == 2:
            messages.append({
                "label": row[0],
                "message": row[1]
            })

# Display basic information
print("SCAMSHIELD AI - DATASET EXPLORATION")
print("-" * 40)

print("\nDataset loaded successfully!")
print("Total messages:", len(messages))

print("\nFirst 5 messages:")
for message in messages[:5]:
    print(message)

# Class distribution
ham_count = sum(1 for item in messages if item["label"] == "ham")
spam_count = sum(1 for item in messages if item["label"] == "spam")

print("\nClass distribution:")
print("Ham (Legitimate):", ham_count)
print("Spam:", spam_count)

print("\nMissing values:")
missing_count = sum(
    1 for item in messages
    if not item["label"] or not item["message"]
)
print("Missing records:", missing_count)

# Message length analysis
message_lengths = [
    len(item["message"]) for item in messages
]

average_length = sum(message_lengths) / len(message_lengths)

print("\nMessage Length Analysis:")
print("Average message length:", round(average_length, 2))
print("Shortest message:", min(message_lengths))
print("Longest message:", max(message_lengths))

# Spam percentage
spam_percentage = (spam_count / len(messages)) * 100
ham_percentage = (ham_count / len(messages)) * 100

print("\nPercentage Distribution:")
print("Ham:", round(ham_percentage, 2), "%")
print("Spam:", round(spam_percentage, 2), "%")

# Compare message lengths by category

ham_lengths = [
    len(item["message"])
    for item in messages
    if item["label"] == "ham"
]

spam_lengths = [
    len(item["message"])
    for item in messages
    if item["label"] == "spam"
]

print("\nHAM vs SPAM MESSAGE LENGTH")
print("-" * 40)

print("Average Ham length:", round(sum(ham_lengths) / len(ham_lengths), 2))
print("Average Spam length:", round(sum(spam_lengths) / len(spam_lengths), 2))

print("\nSample Spam Messages:")
for item in messages:
    if item["label"] == "spam":
        print("-", item["message"])
        if messages.index(item) > 10:
            break
