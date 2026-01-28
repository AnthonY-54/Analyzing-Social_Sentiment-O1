import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# -------------------------------
# Load Cleaned Data
# -------------------------------

df = pd.read_csv("../data/processed/cleaned_data.csv")

print("Dataset loaded successfully.")
print("Total samples:", len(df))

# -------------------------------
# Data Sanity Cleaning (VERY IMPORTANT)
# -------------------------------

# Remove NaN rows
df = df.dropna(subset=["clean_text"])

# Remove empty strings
df = df[df["clean_text"].str.strip() != ""]

# Ensure all values are strings
df["clean_text"] = df["clean_text"].astype(str)

print("After removing empty texts:", len(df))

# -------------------------------
# Define Features and Labels (AFTER cleaning)
# -------------------------------

X = df["clean_text"]
y = df["target"]

# -------------------------------
# Train-Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train size:", len(X_train))
print("Test size:", len(X_test))

# -------------------------------
# TF-IDF Vectorization
# -------------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.8
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF transformation complete.")
print("Feature matrix shape:", X_train_tfidf.shape)

# -------------------------------
# Save Vectorizer and Data
# -------------------------------

with open("../models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("../data/processed/X_train.pkl", "wb") as f:
    pickle.dump(X_train_tfidf, f)

with open("../data/processed/X_test.pkl", "wb") as f:
    pickle.dump(X_test_tfidf, f)

with open("../data/processed/y_train.pkl", "wb") as f:
    pickle.dump(y_train, f)

with open("../data/processed/y_test.pkl", "wb") as f:
    pickle.dump(y_test, f)

with open("../data/processed/X_test_text.pkl", "wb") as f:
    pickle.dump(X_test.tolist(), f)

print("Feature engineering complete. Files saved.")
