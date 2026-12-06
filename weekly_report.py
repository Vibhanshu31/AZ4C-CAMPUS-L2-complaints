
from datetime import date, timedelta
from reviews import load_reviews, weekly_report

reviews = load_reviews()

dates = [date.fromisoformat(r["date"]) for r in reviews]
start = min(dates)
end = max(dates)

week_start = start

while week_start <= end:
    print(f"\n{'=' * 50}")
    print(f"WEEK STARTING: {week_start}")
    print("=" * 50)

    report = weekly_report(reviews, week_start.isoformat())

    for item in report:
        print(f"\nTheme: {item['theme']}")
        print(f"Complaints: {item['count']}")
        print(f"Example: {item['example']}")

    week_start += timedelta(days=7)
