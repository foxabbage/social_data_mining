import argparse
import time
from pathlib import Path
from typing import Dict, List
import pandas as pd
import requests


STEAM_REVIEW_URL = "https://store.steampowered.com/appreviews/{appid}"


def parse_date_utc(date_str: str) -> pd.Timestamp:
    return pd.Timestamp(date_str, tz="UTC")


def timestamp_to_date(ts: int, timezone: str = "UTC") -> str:
    dt = pd.to_datetime(ts, unit="s", utc=True)
    if timezone != "UTC":
        dt = dt.tz_convert(timezone)
    return dt.strftime("%Y-%m-%d")


def fetch_review_votes_for_window(
    appid: int,
    game: str,
    start_date: str,
    end_date: str,
    timezone: str = "UTC",
    sleep_seconds: float = 0.1,
    max_pages: int = 10000,
    include_offtopic_activity: bool = False,
) -> pd.DataFrame:
    start_ts = parse_date_utc(start_date)
    end_ts = parse_date_utc(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    rows: List[Dict] = []
    cursor = "*"
    seen_cursors = set()

    session = requests.Session()

    for page in range(1, max_pages + 1):
        params = {
            "json": 1,
            "filter": "recent",
            "language": "all",
            "review_type": "all",
            "purchase_type": "all",
            "num_per_page": 100,
            "cursor": cursor,
        }
        if include_offtopic_activity:
            params["filter_offtopic_activity"] = 0

        try:
            resp = session.get(STEAM_REVIEW_URL.format(appid=appid), params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            print(f"[ERROR] appid={appid}, page={page}, error={e}")
            time.sleep(3)
            continue

        reviews = data.get("reviews", [])
        if not reviews:
            print(f"[DONE] {game}: no more reviews.")
            break

        page_times = []
        for rev in reviews:
            ts = rev.get("timestamp_created")
            voted_up = rev.get("voted_up")
            review_id = rev.get("recommendationid")

            if ts is None or voted_up is None:
                continue

            dt_utc = pd.to_datetime(ts, unit="s", utc=True)
            page_times.append(dt_utc)

            if start_ts <= dt_utc <= end_ts:
                rows.append({
                    "appid": int(appid),
                    "game": game,
                    "review_id": review_id,
                    "date": timestamp_to_date(ts, timezone=timezone),
                    "voted_up": bool(voted_up),
                })

        min_time = min(page_times) if page_times else None
        max_time = max(page_times) if page_times else None
        print(f"[{game}] page={page}, returned={len(reviews)}, kept={len(rows)}, range={min_time} ~ {max_time}")

        if min_time is not None and min_time < start_ts:
            print(f"[STOP] {game}: reached reviews older than {start_date}")
            break

        next_cursor = data.get("cursor")
        if not next_cursor:
            break
        if next_cursor in seen_cursors:
            print(f"[STOP] {game}: repeated cursor detected.")
            break

        seen_cursors.add(next_cursor)
        cursor = next_cursor
        time.sleep(sleep_seconds)

    return pd.DataFrame(rows)


def aggregate_daily_reviews(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame(columns=[
            "appid", "game", "date",
            "review_count", "positive_count", "negative_count",
            "positive_rate", "negative_rate",
        ])

    daily = (
        raw_df.groupby(["appid", "game", "date"], as_index=False)
        .agg(
            review_count=("review_id", "count"),
            positive_count=("voted_up", "sum"),
        )
    )
    daily["negative_count"] = daily["review_count"] - daily["positive_count"]
    daily["positive_rate"] = daily["positive_count"] / daily["review_count"]
    daily["negative_rate"] = daily["negative_count"] / daily["review_count"]
    return daily.sort_values(["appid", "date"]).reset_index(drop=True)


def make_complete_daily_index(games: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for _, row in games.iterrows():
        dates = pd.date_range(row["start_date"], row["end_date"], freq="D")
        frames.append(pd.DataFrame({
            "appid": int(row["appid"]),
            "game": row["game"],
            "date": dates.strftime("%Y-%m-%d"),
        }))
    full = pd.concat(frames, ignore_index=True)

    out = full.merge(daily, on=["appid", "game", "date"], how="left")
    for col in ["review_count", "positive_count", "negative_count"]:
        out[col] = out[col].fillna(0).astype(int)

    # 没有评论的日期，positive_rate/negative_rate 保留 NaN，后续可做 rolling 或单独分析。
    return out.sort_values(["appid", "date"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", default="data/games.csv")
    parser.add_argument("--output-daily", default="data/reviews_daily.csv")
    parser.add_argument("--output-minimal", default=None)
    parser.add_argument("--timezone", default="UTC")
    parser.add_argument("--sleep", type=float, default=0.1)
    parser.add_argument("--max-pages", type=int, default=10000)
    parser.add_argument("--include-offtopic-activity", action="store_true")
    args = parser.parse_args()

    games = pd.read_csv(args.games)
    required = {"appid", "game", "start_date", "end_date"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games.csv missing columns: {missing}")

    all_raw = []
    for _, row in games.iterrows():
        print("=" * 80)
        print(f"Fetching reviews: {row['game']} ({row['appid']})")
        one = fetch_review_votes_for_window(
            appid=int(row["appid"]),
            game=row["game"],
            start_date=str(row["start_date"]),
            end_date=str(row["end_date"]),
            timezone=args.timezone,
            sleep_seconds=args.sleep,
            max_pages=args.max_pages,
            include_offtopic_activity=args.include_offtopic_activity,
        )
        all_raw.append(one)

    raw_df = pd.concat(all_raw, ignore_index=True) if all_raw else pd.DataFrame()
    daily = aggregate_daily_reviews(raw_df)
    complete = make_complete_daily_index(games, daily)

    Path(args.output_daily).parent.mkdir(parents=True, exist_ok=True)
    complete.to_csv(args.output_daily, index=False, encoding="utf-8-sig")
    print(f"Saved: {args.output_daily}")

    if args.output_minimal:
        Path(args.output_minimal).parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(args.output_minimal, index=False, encoding="utf-8-sig")
        print(f"Saved minimal review-level data: {args.output_minimal}")

    print(complete.head())
    print()
    print(complete.groupby(["appid", "game"])[["review_count", "positive_count", "negative_count"]].sum())


if __name__ == "__main__":
    main()
