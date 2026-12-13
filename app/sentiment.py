
import plotly.express as px
import pandas as pd

from app.distilbert_model import predict_sentiments


def create_sentiment_chart(pos, neg, neu):
    fig = px.pie(
        names=["Positive", "Negative", "Neutral"],
        values=[pos, neg, neu],
        title="Sentiment Distribution"
    )

    fig.update_traces(
        textinfo="none",
        hovertemplate="<b>%{label}</b><br>Percentage: %{value}%<extra></extra>"
    )

    return fig.to_html(full_html=False)


def create_rating_chart(ratings):
    df = pd.DataFrame(ratings, columns=["Ratings"])

    fig = px.histogram(
        df,
        x="Ratings",
        nbins=5,
        title="Rating Distribution"
    )

    fig.update_traces(
        hovertemplate="<b>Rating %{x}</b><br>Reviews: %{y}<extra></extra>"
    )

    fig.update_layout(
        xaxis_title="Rating",
        yaxis_title="Number of Reviews"
    )

    return fig.to_html(full_html=False)


def analyze_sentiment(reviews, ratings=None):

    sentiments = predict_sentiments(reviews)

    if not sentiments:
        return {}

    total = len(sentiments)

    pos = sentiments.count("Positive")
    neg = sentiments.count("Negative")
    neu = sentiments.count("Neutral")

    positive_percent = round((pos / total) * 100, 2)
    negative_percent = round((neg / total) * 100, 2)
    neutral_percent = round((neu / total) * 100, 2)

    sentiment_chart = create_sentiment_chart(
        positive_percent,
        negative_percent,
        neutral_percent
    )

    rating_chart = None

    if ratings:
        rating_chart = create_rating_chart(ratings)

    return {
        "positive_percent": positive_percent,
        "negative_percent": negative_percent,
        "neutral_percent": neutral_percent,
        "sentiment_chart": sentiment_chart,
        "rating_chart": rating_chart
    }
