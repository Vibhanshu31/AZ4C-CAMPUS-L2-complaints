
"""Theme and sentiment classification for TiffinRocket reviews."""

from __future__ import annotations

import csv
from pathlib import Path
from datetime import date, timedelta
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression


THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other",
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"

_models = None


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load every review from CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_model():
    """Create a model using word and character features."""

    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                strip_accents="unicode",
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=1,
                sublinear_tf=True,
            ),
        ),
    ])

    return Pipeline([
        ("features", features),
        (
            "classifier",
           LogisticRegression(
             max_iter=2000,
              class_weight=None,
             C=1.0,
            ),
        ),
    ])


def train_models():
    """Train separate models for theme and sentiment."""

    global _models

    reviews = load_reviews()

    labelled = [
        row for row in reviews
        if row.get("theme") in THEMES
        and row.get("sentiment") in SENTIMENTS
        and row.get("text")
    ]

    if not labelled:
        raise ValueError("No labelled reviews found in reviews.csv")

    texts = [row["text"].lower() for row in labelled]
    themes = [row["theme"] for row in labelled]
    sentiments = [row["sentiment"] for row in labelled]

    theme_model = build_model()
    sentiment_model = build_model()

    theme_model.fit(texts, themes)
    sentiment_model.fit(texts, sentiments)

    _models = (theme_model, sentiment_model)

    return _models


def classify(texts: list[str]) -> list[dict]:
    """Classify review themes and sentiments."""

    if not texts:
        return []

    if _models is None:
        train_models()

    theme_model, sentiment_model = _models

    cleaned = [str(text or "").lower() for text in texts]

    predicted_themes = theme_model.predict(cleaned)
    predicted_sentiments = sentiment_model.predict(cleaned)

    return [
        {
            "theme": theme,
            "sentiment": sentiment,
        }
        for theme, sentiment in zip(
            predicted_themes,
            predicted_sentiments,
        )
    ]


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Generate the top three negative complaint themes for a week."""

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    counts = Counter()
    examples = {}
    earliest = {}

    for index, review in enumerate(reviews):
        review_date = date.fromisoformat(review["date"])

        if not start <= review_date <= end:
            continue

        text = review["text"]

        if review.get("theme") and review.get("sentiment"):
            theme = review["theme"]
            sentiment = review["sentiment"]
        else:
            result = classify([text])[0]
            theme = result["theme"]
            sentiment = result["sentiment"]

        if sentiment != "negative" or theme == "other":
            continue

        counts[theme] += 1
        key = (review_date, index)

        if theme not in earliest or key < earliest[theme]:
            earliest[theme] = key
            examples[theme] = text

    sorted_themes = sorted(
        counts,
        key=lambda theme: (-counts[theme], theme),
    )

    return [
        {
            "theme": theme,
            "count": counts[theme],
            "example": examples[theme],
        }
        for theme in sorted_themes[:3]
    ]
