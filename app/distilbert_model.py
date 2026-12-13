
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "app/DistilBERT_Model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

def predict_sentiments(reviews):
    inputs = tokenizer(
        reviews,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.argmax(outputs.logits, dim=1)

    return [LABELS[p.item()] for p in predictions]
