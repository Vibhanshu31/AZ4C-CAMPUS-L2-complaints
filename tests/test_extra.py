
from reviews import classify, weekly_report


def test_classify_empty_input():
    assert classify([]) == []


def test_classify_returns_valid_labels():
    results = classify([
        "The biryani was ice cold",
        "The rider shouted at me",
    ])

    assert len(results) == 2

    for result in results:
        assert result["theme"] in (
            "late_delivery", "cold_food", "wrong_item",
            "rude_staff", "price", "app_issue", "other"
        )
        assert result["sentiment"] in (
            "positive", "negative", "neutral"
        )


def test_weekly_report_tie_breaking():
    reviews = [
        {
            "date": "2026-09-21",
            "text": "Cold food example",
            "theme": "cold_food",
            "sentiment": "negative",
        },
        {
            "date": "2026-09-22",
            "text": "Late delivery example",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
        {
            "date": "2026-09-23",
            "text": "Another cold food complaint",
            "theme": "cold_food",
            "sentiment": "negative",
        },
        {
            "date": "2026-09-24",
            "text": "Another late complaint",
            "theme": "late_delivery",
            "sentiment": "negative",
        },
    ]

    result = weekly_report(reviews, "2026-09-21")

    assert result[0]["theme"] == "cold_food"
    assert result[0]["count"] == 2
    assert result[0]["example"] == "Cold food example"
