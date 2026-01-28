import streamlit as st
import pickle

# -------------------------------
# Load Model and Vectorizer
# -------------------------------

with open("../models/sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("../models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# -------------------------------
# Page Config
# -------------------------------

st.set_page_config(page_title="AI Sentiment Analyzer", layout="centered")

st.title("🧠 AI Sentiment Analyzer")
st.write("Analyze sentiment of text related to AI, jobs, or any topic.")

# -------------------------------
# User Input
# -------------------------------

user_input = st.text_area("Enter text here:")

# -------------------------------
# Prediction
# -------------------------------

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        text_vector = vectorizer.transform([user_input])
        prediction = model.predict(text_vector)[0]

        if prediction == 1:
            st.success("Positive Sentiment 😊")
        else:
            st.error("Negative Sentiment 😞")
