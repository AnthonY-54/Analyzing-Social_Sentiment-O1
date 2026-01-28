🧠 Social Media Sentiment Analyzer

Classical NLP Project using TF-IDF & Logistic Regression

📌 Project Overview

An end-to-end Natural Language Processing (NLP) pipeline that analyzes sentiment in social media text.
The system classifies text as positive or negative using classical machine learning techniques.

Trained on the Sentiment140 dataset (1.6M tweets) and deployed through a Streamlit web app for real-time predictions.

🎯 Objectives

1. Build a complete NLP pipeline
2. Handle noisy social media text
3. Apply TF-IDF and N-gram feature engineering
4. Train and evaluate a machine learning model
5. Perform model interpretability and error analysis
6. Deploy the model as an application

## 🛠️ Technologies Used

| Category | Tools |
|----------|------|
| Language | Python |
| NLP | NLTK, Scikit-learn |
| Data Handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Model | Logistic Regression |
| Feature Extraction | TF-IDF (Unigrams + Bigrams) |
| Deployment | Streamlit |


## 📂 Project Structure

```text
social-sentiment-analyzer/
│
├── data/
│   ├── raw/                # Original dataset
│   └── processed/          # Cleaned data & feature files
│
├── models/                 # Saved model and vectorizer
│
├── src/
│   ├── data_understanding.py
│   ├── preprocessing_advanced.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── error_analysis.py
│   └── app.py              # Streamlit app
│
└── README.md
```



🔄 Workflow

1. Data loading (Sentiment140 dataset)

2. Advanced preprocessing (URL removal, negations, lemmatization, stopwords)

3. Feature engineering using TF-IDF + N-grams

4. Model training with Logistic Regression

5. Evaluation using standard classification metrics

6. Error analysis to understand model limitations

7. Deployment via Streamlit app

📊 Model Performance

Metric	Score
Accuracy	~78.6%
F1 Score	~0.79
Dataset Size	1.6 Million Tweets

Strong performance for classical NLP. Main limitations involve sarcasm and contextual nuance.

💡 Key Learnings

1. Importance of preprocessing in NLP
2. Handling noisy real-world text
3. Effectiveness of TF-IDF + N-grams
4. Model interpretability techniques
5. Full ML pipeline design
6. Deploying ML systems as applications

⚠️ Limitations

1. Weak with sarcasm
2. Limited contextual understanding
3. Cannot capture complex emotions
