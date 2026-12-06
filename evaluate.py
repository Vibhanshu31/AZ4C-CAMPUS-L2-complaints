
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from reviews.classifier import load_reviews, build_model

reviews = [
    r for r in load_reviews()
    if r.get("theme") and r.get("sentiment")
]

texts = [r["text"].lower() for r in reviews]

def compare_models(labels, task):
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=21,
        stratify=labels
    )

    # Approach 1: Word TF-IDF
    word_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            C=2.0
        ))
    ])

    word_model.fit(X_train, y_train)
    word_predictions = word_model.predict(X_test)

    # Approach 2: Word + character TF-IDF
    combined_model = build_model()
    combined_model.fit(X_train, y_train)
    combined_predictions = combined_model.predict(X_test)

    print(f"\n{'=' * 40}")
    print(task)
    print("=" * 40)

    print(
        "Word TF-IDF accuracy:",
        round(accuracy_score(y_test, word_predictions), 4)
    )

    print(
        "Word + Character accuracy:",
        round(accuracy_score(y_test, combined_predictions), 4)
    )


compare_models(
    [r["theme"] for r in reviews],
    "THEME CLASSIFICATION"
)

compare_models(
    [r["sentiment"] for r in reviews],
    "SENTIMENT CLASSIFICATION"
)
