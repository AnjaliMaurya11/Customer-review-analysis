
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# Project paths
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "dataset" / "splits"
MODEL_DIR = APP_DIR / "models"

# Load the same dataset splits used for DistilBERT
train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

# Remove rows with missing reviews or labels
train_df = train_df.dropna(subset=["cleaned_review", "label"])
test_df = test_df.dropna(subset=["cleaned_review", "label"])

X_train = train_df["cleaned_review"].astype(str)
y_train = train_df["label"].astype(int)

X_test = test_df["cleaned_review"].astype(str)
y_test = test_df["label"].astype(int)

print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))

# Convert text into TF-IDF features
vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

print("\nTraining Logistic Regression...")
model.fit(X_train_tfidf, y_train)

# Predict test data
predictions = model.predict(X_test_tfidf)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, predictions)

precision, recall, f1, _ = precision_recall_fscore_support(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("\n========== LOGISTIC REGRESSION RESULTS ==========")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1 Score: {f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1, 2],
    target_names=["Negative", "Neutral", "Positive"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=[0, 1, 2]))

# Save model and vectorizer separately in a new folder
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_DIR / "logistic_regression_baseline.joblib")
joblib.dump(vectorizer, MODEL_DIR / "logistic_regression_vectorizer.joblib")

print("\nModel and vectorizer saved successfully!")
