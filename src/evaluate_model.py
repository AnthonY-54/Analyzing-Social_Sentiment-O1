import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

# -------------------------------
# Load Model and Data
# -------------------------------

with open("../models/sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("../models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("../data/processed/X_test.pkl", "rb") as f:
    X_test = pickle.load(f)

with open("../data/processed/y_test.pkl", "rb") as f:
    y_test = pickle.load(f)

print("Model and data loaded successfully.")

# -------------------------------
# Predictions
# -------------------------------

y_pred = model.predict(X_test)

# -------------------------------
# Classification Report
# -------------------------------

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------------------
# Confusion Matrix
# -------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# -------------------------------
# Top Influential Words
# -------------------------------

feature_names = np.array(vectorizer.get_feature_names_out())
coefficients = model.coef_[0]

top_positive_indices = np.argsort(coefficients)[-20:]
top_negative_indices = np.argsort(coefficients)[:20]

print("\nTop Positive Words:")
for word in feature_names[top_positive_indices][::-1]:
    print(word)

print("\nTop Negative Words:")
for word in feature_names[top_negative_indices]:
    print(word)
