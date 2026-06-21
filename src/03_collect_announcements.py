import argparse
import time
from pathlib import Path
from datetime import datetime
import pandas as pd
import requests


STEAM_NEWS_URL = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"


def collect_news_for_app(appid: int, game: str, count: int = 100, maxlength: int = 5000) -> pd.DataFrame:
    params = {
        "appid": int(appid),
        "count": int(count),
        "maxlength": int(maxlength),
        "format": "json",
    }
    resp = requests.get(STEAM_NEWS_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    rows = []
    for item in data.get("appnews", {}).get("newsitems", []):
        ts = item.get("date")
        dt = datetime.fromtimestamp(ts) if ts is not None else None
        rows.append({
            "appid": int(appid),
            "game": game,
            "gid": item.get("gid"),
            "title": item.get("title", ""),
            "date": dt.date().isoformat() if dt else None,
            "timestamp": dt.isoformat(sep=" ") if dt else None,
            "contents": item.get("contents", ""),
            "url": item.get("url", ""),
            "feedlabel": item.get("feedlabel", ""),
            "feedname": item.get("feedname", ""),
        })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", default="data/games.csv")
    parser.add_argument("--output", default="data/announcements_raw.csv")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--maxlength", type=int, default=5000)
    parser.add_argument("--sleep", type=float, default=0.3)
    args = parser.parse_args()

    games = pd.read_csv(args.games)
    required = {"appid", "game"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games.csv missing columns: {missing}")

    frames = []
    for _, row in games.drop_duplicates("appid").iterrows():
        print(f"Collecting announcements: {row['game']} ({row['appid']})")
        try:
            df = collect_news_for_app(
                appid=int(row["appid"]),
                game=row["game"],
                count=args.count,
                maxlength=args.maxlength,
            )
            frames.append(df)
        except Exception as e:
            print(f"[ERROR] {row['game']} ({row['appid']}): {e}")
        time.sleep(args.sleep)

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved: {args.output}")
    print(out.head())


if __name__ == "__main__":
    main()
