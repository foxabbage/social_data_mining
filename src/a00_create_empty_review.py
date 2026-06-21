# src/02_make_empty_reviews_daily.py

from pathlib import Path
import pandas as pd


def main():
    games = pd.read_csv("data/games.csv")

    rows = []

    for _, row in games.iterrows():
        dates = pd.date_range(row["start_date"], row["end_date"], freq="D")

        for d in dates:
            rows.append({
                "appid": int(row["appid"]),
                "game": row["game"],
                "date": d.strftime("%Y-%m-%d"),
                "review_count": 0,
                "positive_count": 0,
                "negative_count": 0,
                "positive_rate": None,
                "negative_rate": None,
            })

    out = pd.DataFrame(rows)
    Path("data").mkdir(exist_ok=True)
    out.to_csv("data/reviews_daily_empty.csv", index=False, encoding="utf-8-sig")

    print("Saved: data/reviews_daily_empty.csv")
    print(out.head())


if __name__ == "__main__":
    main()