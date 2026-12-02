
from sklearn.feature_extraction.text import TfidfVectorizer

# Sample SMS messages
sample_messages = [
    "Congratulations you won a free prize",
    "Claim your free reward now",
    "Are you coming to college today",
    "I will meet you tomorrow"
]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert text into numerical features
tfidf_matrix = vectorizer.fit_transform(sample_messages)

# Display results
print("SCAMSHIELD AI - TF-IDF EXPLORATION")
print("-" * 40)

print("\nVocabulary:")
print(vectorizer.get_feature_names_out())

print("\nTF-IDF Matrix Shape:")
print(tfidf_matrix.shape)

print("\nTF-IDF Values:")
print(tfidf_matrix.toarray().round(3))
