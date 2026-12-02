
from pathlib import Path
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# 1. Dataset path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "SMSSpamCollection"

# 2. Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# 3. Load dataset
messages = []
labels = []

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    for line in file:
        line = line.rstrip("\r\n")
        label, separator, message = line.partition("\t")

        if separator and label in ("ham", "spam"):
            messages.append(clean_text(message))
            labels.append(label)

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# 5. Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

# Fit only on training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform test data using the same vocabulary
X_test_tfidf = vectorizer.transform(X_test)

# 6. Display results
print("=" * 50)
print("SCAMSHIELD AI - FULL DATASET TF-IDF")
print("=" * 50)

print("\nTotal messages:", len(messages))
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))

print("\nTraining TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)

print("\nVocabulary size:", len(vectorizer.get_feature_names_out()))

print("\nTraining class distribution:")
print("Ham:", y_train.count("ham"))
print("Spam:", y_train.count("spam"))

print("\nTesting class distribution:")
print("Ham:", y_test.count("ham"))
print("Spam:", y_test.count("spam"))

print("\nFull dataset TF-IDF extraction completed!")
