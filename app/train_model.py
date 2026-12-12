
import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Load dataset
df = pd.read_csv("dataset/cleaned_reviews.csv")

# Remove rows with missing model input or target
df = df.dropna(subset=["cleaned_review", "Sentiment"]).copy()

# Ensure sentiment is integer
df["Sentiment"] = df["Sentiment"].astype(int)

# Verify sentiment classes
print("Sentiment distribution:")
print(df["Sentiment"].value_counts().sort_index())

assert set(df["Sentiment"].unique()) == {0, 1, 2}, \
    "Expected sentiment labels: 0, 1, 2"

# Split 70% training and 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["Sentiment"]
)

# Split temporary data into 15% validation and 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["Sentiment"]
)

# Save datasets
output_dir = "dataset/splits"
os.makedirs(output_dir, exist_ok=True)

train_df.to_csv(f"{output_dir}/train.csv", index=False)
val_df.to_csv(f"{output_dir}/validation.csv", index=False)
test_df.to_csv(f"{output_dir}/test.csv", index=False)

# Display results
for name, data in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name}: {len(data)} reviews")
    print(data["Sentiment"].value_counts().sort_index())

print("\nAll datasets saved successfully!")

train_reviews = set(train_df["cleaned_review"])
val_reviews = set(val_df["cleaned_review"])
test_reviews = set(test_df["cleaned_review"])


