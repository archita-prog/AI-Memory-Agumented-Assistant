"""The assistant's mood: a number from -1 (upset) to +1 (ecstatic)."""
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()


def score_text(text):
    return _analyzer.polarity_scores(text)["compound"]


def next_valence(previous, text, scorer=score_text):
    """Old mood fades; the new message pushes it up or down."""
    value = 0.8 * previous + 0.4 * scorer(text)
    return round(max(-1.0, min(1.0, value)), 3)


def label(valence):
    if valence >= 0.6:
        return "ecstatic", "🤩"
    if valence >= 0.3:
        return "happy", "😊"
    if valence >= 0.05:
        return "content", "🙂"
    if valence > -0.05:
        return "neutral", "😐"
    if valence > -0.4:
        return "melancholy", "😔"
    if valence > -0.6:
        return "sad", "😢"
    return "upset", "😠"
