
from app.distilbert_model import predict_sentiments

reviews = [
    "I absolutely love this product!",
    "The product is okay, nothing special.",
    "Very disappointed with this purchase."
]

predictions = predict_sentiments(reviews)

for review, sentiment in zip(reviews, predictions):
    print(review, "->", sentiment)
