import pickle
import pandas as pd

# -------------------------------
# Load Model and Data
# -------------------------------

with open("../models/sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("../data/processed/X_test.pkl", "rb") as f:
    X_test = pickle.load(f)

with open("../data/processed/y_test.pkl", "rb") as f:
    y_test = pickle.load(f)

with open("../data/processed/X_test_text.pkl", "rb") as f:
    X_test_text = pickle.load(f)

print("Model and test data loaded successfully.")

# -------------------------------
# Predictions
# -------------------------------

y_pred = model.predict(X_test)

# -------------------------------
# Create Results DataFrame
# -------------------------------

results_df = pd.DataFrame({
    "text": X_test_text,
    "actual": y_test.values,
    "predicted": y_pred
})

# -------------------------------
# Misclassified Examples
# -------------------------------

errors = results_df[results_df["actual"] != results_df["predicted"]]

print("\nTotal misclassified samples:", len(errors))

print("\nSample False Positives (Predicted -> POSITIVE but actually -> NEGATIVE):\n")
print(errors[(errors["actual"] == 0) & (errors["predicted"] == 1)]["text"].head(10))

print("\nSample False Negatives (Predicted -> NEGATIVE but actually -> POSITIVE):\n")
print(errors[(errors["actual"] == 1) & (errors["predicted"] == 0)]["text"].head(10))
