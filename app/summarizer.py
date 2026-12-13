
def generate_summary(reviews, sentiment_result, keywords):

    if not reviews:
        return "No reviews available."

    summary_parts = []

    # SENTIMENT INSIGHT
    pos = sentiment_result.get("positive_percent", 0)
    neg = sentiment_result.get("negative_percent", 0)
    neu = sentiment_result.get("neutral_percent", 0)

    if pos > 60:
        summary_parts.append(
            "Overall customer sentiment is strongly positive."
        )
    elif neg > 40:
        summary_parts.append(
            "Customer sentiment shows significant dissatisfaction."
        )
    elif neu > 50:
        summary_parts.append(
            "Most customer feedback is neutral."
        )
    else:
        summary_parts.append(
            "Customer feedback reflects a mix of positive and negative experiences."
        )

    # KEYWORD INSIGHT
    if keywords:
        common_keywords = [phrase for phrase, count in keywords[:3]]

        summary_parts.append(
            "Common themes in customer reviews include "
            + ", ".join(common_keywords)
            + "."
        )

    return " ".join(summary_parts)
