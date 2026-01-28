import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


# -------------------------------
# Text Cleaning Functions
# -------------------------------

def remove_urls_mentions(text):
    text = re.sub(r"https?\S+|www\S+", "", text)   # Remove URLs
    text = re.sub(r"@\w+", "", text)             # Remove @mentions
    return text


def normalize_repeated_chars(text):
    # "soooo goooood" -> "soo good"
    return re.sub(r'(.)\1{2,}', r'\1\1', text)


def handle_negations(text):
    # not good -> not_good
    text = re.sub(r"\bnot\s+(\w+)", r"not_\1", text)
    text = re.sub(r"\bno\s+(\w+)", r"no_\1", text)
    return text


def remove_special_chars(text):
    return re.sub(r"[^a-zA-Z\s]", "", text)


def lemmatize_text(text):
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return " ".join(words)


# -------------------------------
# Main Preprocessing Pipeline
# -------------------------------

def preprocess_text(text):
    text = text.lower()
    text = remove_urls_mentions(text)
    text = normalize_repeated_chars(text)
    text = handle_negations(text)
    text = remove_special_chars(text)
    text = lemmatize_text(text)
    return text


# -------------------------------
# Run Script
# -------------------------------

if __name__ == "__main__":
    # df = pd.read_csv(r"C:\Users\AKSHAT\Desktop\Sentiment_Analysis\Social_sentiment_analyzer\data\raw\training.1600000.processed.noemoticon.csv",
    #                  encoding="latin-1", header=None)
    # df.columns = ["target", "id", "date", "flag", "user", "text"]
    #
    # df = df[["target", "text"]]
    # df["target"] = df["target"].replace(4, 1)
    #
    # print("Preprocessing started...")
    # df["clean_text"] = df["text"].apply(preprocess_text)
    #
    # df.to_csv(r"C:\Users\AKSHAT\Desktop\Sentiment_Analysis\Social_sentiment_analyzer\data\processed\cleaned_data.csv", index=False)
    # print("Preprocessing complete. File saved in data/processed/")
    df = pd.read_csv(r"C:\Users\AKSHAT\Desktop\Sentiment_Analysis\Social_sentiment_analyzer\data\processed\cleaned_data.csv", encoding="latin-1", header=None)
    print(df.head())