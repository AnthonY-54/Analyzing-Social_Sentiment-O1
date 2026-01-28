import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# Load Features
# -------------------------------

with open("../data/processed/X_train.pkl", "rb") as f:
    X_train = pickle.load(f)

with open("../data/processed/X_test.pkl", "rb") as f:
    X_test = pickle.load(f)

with open("../data/processed/y_train.pkl", "rb") as f:
    y_train = pickle.load(f)

with open("../data/processed/y_test.pkl", "rb") as f:
    y_test = pickle.load(f)

print("Feature data loaded successfully.")

# -------------------------------
# Train Logistic Regression Model
# -------------------------------

model = LogisticRegression(max_iter=2000, n_jobs=-1)

print("Training model...")
model.fit(X_train, y_train)

print("Training complete.")

# -------------------------------
# Evaluate Model
# -------------------------------

y_pred = model.predict(X_test)

print("\nModel Evaluation:\n")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------------------
# Save Model
# -------------------------------

with open("../models/sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully.")
