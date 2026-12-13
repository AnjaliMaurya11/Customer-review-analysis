
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK resources
nltk.download('punkt')
nltk.download('stopwords')


# 1. Clean individual review text
def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # Tokenize text
    words = word_tokenize(text)

    # Remove stopwords but preserve negation words
    stop_words = set(stopwords.words('english'))
    stop_words = stop_words - {'not', 'no', 'nor', 'never'}

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# 2. Convert ratings into sentiment labels
def get_sentiment(rating):

    if rating in [1, 2]:
        return 0       # Negative

    elif rating == 3:
        return 1       # Neutral

    elif rating in [4, 5]:
        return 2       # Positive

    return None


# 3. Preprocess uploaded CSV
def preprocess_csv(file):

    df = pd.read_csv(file)

    print("\nOriginal dataset shape:", df.shape)

    # Check required columns
    if "Review Text" not in df.columns:
        raise Exception("'Review Text' column not found!")

    if "Rating" not in df.columns:
        raise Exception("'Rating' column not found!")

    # Remove unnecessary index column
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove rows with missing or empty reviews
    df = df.dropna(subset=["Review Text"])
    df = df[df["Review Text"].astype(str).str.strip() != ""]

    # Remove rows with invalid ratings
    df = df[df["Rating"].isin([1, 2, 3, 4, 5])]

    # Clean review text
    df["cleaned_review"] = df["Review Text"].apply(clean_text)

    # Convert ratings into sentiment labels
    df["Sentiment"] = df["Rating"].apply(get_sentiment)

    # Create integer labels
    df["label"] = df["Sentiment"].astype(int)

    # Keep only required columns
    df = df[[
        "Review Text",
        "Rating",
        "cleaned_review",
        "Sentiment",
        "label"
    ]]

    print("\nCleaned dataset shape:", df.shape)
    print("\nSentiment distribution:")
    print(df["Sentiment"].value_counts().sort_index())

    print("\nMissing values:")
    print(df.isnull().sum())

    # Return cleaned data without saving to CSV
    return df


# 4. Preprocess manually entered reviews
def preprocess_manual(text):

    reviews = text.split('\n')

    cleaned = [
        clean_text(review)
        for review in reviews
        if review.strip() != ""
    ]

    return cleaned
