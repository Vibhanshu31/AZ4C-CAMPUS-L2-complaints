
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from reviews.classifier import load_reviews, build_model

reviews = [
    r for r in load_reviews()
    if r.get("theme") and r.get("sentiment")
]

texts = [r["text"].lower() for r in reviews]
labels = [r["theme"] for r in reviews]

# Prepare 1,000 reviews for benchmarking
benchmark_texts = (texts * (1000 // len(texts) + 1))[:1000]

models = {
    "Word TF-IDF": Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            C=2.0
        ))
    ]),
    "Word + Character TF-IDF": build_model()
}

for name, model in models.items():
    start = time.perf_counter()
    model.fit(texts, labels)
    training_time = time.perf_counter() - start

    # Warm-up prediction
    model.predict(benchmark_texts[:10])

    start = time.perf_counter()
    model.predict(benchmark_texts)
    prediction_time = time.perf_counter() - start

    print(f"\n{name}")
    print(f"Training time: {training_time:.4f} seconds")
    print(f"Time for 1,000 reviews: {prediction_time:.4f} seconds")
    print("Monetary cost: $0 (local open-source processing)")
