
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

MODEL_DIR = "app/DistilBERT_Model"
TEST_FILE = "app/dataset/splits/test.csv"
BATCH_SIZE = 8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading trained model and tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()

print("Loading test dataset...")

df = pd.read_csv(TEST_FILE)
df = df.dropna(subset=["label"])
df["cleaned_review"] = df["cleaned_review"].fillna("")

reviews = df["cleaned_review"].astype(str).tolist()
actual_labels = df["label"].astype(int).tolist()

predictions = []

print("Evaluating test reviews...")

for i in range(0, len(reviews), BATCH_SIZE):
    batch_reviews = reviews[i:i + BATCH_SIZE]

    inputs = tokenizer(
        batch_reviews,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    batch_predictions = torch.argmax(outputs.logits, dim=1)
    predictions.extend(batch_predictions.cpu().tolist())

print("\n========== MODEL EVALUATION ==========")

print("Total test reviews:", len(actual_labels))

print("Accuracy:",
      round(accuracy_score(actual_labels, predictions), 4))

print("Precision (Macro):",
      round(precision_score(actual_labels, predictions,
                            average="macro", zero_division=0), 4))

print("Recall (Macro):",
      round(recall_score(actual_labels, predictions,
                         average="macro", zero_division=0), 4))

print("F1 Score (Macro):",
      round(f1_score(actual_labels, predictions,
                     average="macro", zero_division=0), 4))

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    actual_labels,
    predictions,
    labels=[0, 1, 2],
    target_names=["Negative", "Neutral", "Positive"],
    zero_division=0
))

print("\n========== CONFUSION MATRIX ==========")

matrix = confusion_matrix(
    actual_labels,
    predictions,
    labels=[0, 1, 2]
)

print(pd.DataFrame(
    matrix,
    index=["Actual Negative", "Actual Neutral", "Actual Positive"],
    columns=["Predicted Negative", "Predicted Neutral", "Predicted Positive"]
))