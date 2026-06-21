import argparse
from pathlib import Path
import pandas as pd


def clean_numeric_series(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"": None, "nan": None, "None": None})
        .pipe(pd.to_numeric, errors="coerce")
    )


def process_one_steamdb_csv(
    input_csv: str,
    appid: int,
    game: str,
    start_date: str | None = None,
    end_date: str | None = None,
    shift_average_to_previous_day: bool = False,
) -> pd.DataFrame:
    path = Path(input_csv)
    if not path.exists():
        raise FileNotFoundError(f"SteamDB raw CSV not found: {path}")

    df = pd.read_csv(path)

    required = {"DateTime", "Players", "Average Players"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {missing}. Existing: {list(df.columns)}")

    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    df = df.dropna(subset=["DateTime"]).copy()

    df["Players"] = clean_numeric_series(df["Players"])
    df["Average Players"] = clean_numeric_series(df["Average Players"])

    df["date"] = df["DateTime"].dt.date
    df["time"] = df["DateTime"].dt.strftime("%H:%M:%S")

    peak_daily = (
        df.groupby("date", as_index=False)
        .agg(
            daily_peak_players=("Players", "max"),
            obs_count=("Players", "count"),
        )
    )

    midnight = df[df["time"] == "00:00:00"].copy()
    if shift_average_to_previous_day:
        midnight["date"] = (
            pd.to_datetime(midnight["date"]) - pd.Timedelta(days=1)
        ).dt.date

    avg_daily = (
        midnight.dropna(subset=["Average Players"])
        .groupby("date", as_index=False)
        .agg(daily_avg_players=("Average Players", "first"))
    )

    out = peak_daily.merge(avg_daily, on="date", how="left")
    out.insert(0, "game", game)
    out.insert(0, "appid", int(appid))

    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")

    if start_date:
        out = out[out["date"] >= str(start_date)]
    if end_date:
        out = out[out["date"] <= str(end_date)]

    out["has_avg_players"] = out["daily_avg_players"].notna().astype(int)
    out["daily_peak_players"] = out["daily_peak_players"].round().astype("Int64")
    out["daily_avg_players"] = out["daily_avg_players"].round(3)

    out = out.sort_values(["appid", "date"]).reset_index(drop=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", default="data/games.csv")
    parser.add_argument("--output", default="data/players_daily.csv")
    parser.add_argument("--shift-average-to-previous-day", action="store_true")
    args = parser.parse_args()

    games = pd.read_csv(args.games)
    required = {"appid", "game", "steamdb_csv", "start_date", "end_date"}
    missing = required - set(games.columns)
    if missing:
        raise ValueError(f"games.csv missing columns: {missing}")

    all_out = []
    for _, row in games.iterrows():
        print(f"Processing SteamDB CSV: {row['game']} ({row['appid']})")
        one = process_one_steamdb_csv(
            input_csv=row["steamdb_csv"],
            appid=int(row["appid"]),
            game=row["game"],
            start_date=row["start_date"],
            end_date=row["end_date"],
            shift_average_to_previous_day=args.shift_average_to_previous_day,
        )
        all_out.append(one)

    out = pd.concat(all_out, ignore_index=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")

    print(f"Saved: {args.output}")
    print(out.head())
    print()
    print("Missing daily_avg_players by game:")
    print(out.groupby(["appid", "game"])["daily_avg_players"].apply(lambda x: x.isna().sum()))


if __name__ == "__main__":
    main()
