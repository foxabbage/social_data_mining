import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_csv_date(path: str, date_cols=("date",)) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", default="data/games.csv")
    parser.add_argument("--events", default="data/events.csv")
    parser.add_argument("--players", default="data/players_daily.csv")
    parser.add_argument("--reviews", default="data/reviews_daily.csv")
    parser.add_argument("--announcements", default="data/announcements_labeled.csv")
    parser.add_argument("--output", default="data/event_panel.csv")
    args = parser.parse_args()

    games = pd.read_csv(args.games)
    events = pd.read_csv(args.events)
    players = load_csv_date(args.players)
    reviews = load_csv_date(args.reviews)
    ann = load_csv_date(args.announcements) if Path(args.announcements).exists() else pd.DataFrame()

    # 1. 合并在线人数和评论
    panel = players.merge(
        reviews,
        on=["appid", "game", "date"],
        how="left",
    )

    for col in ["review_count", "positive_count", "negative_count"]:
        if col not in panel.columns:
            panel[col] = 0
        panel[col] = panel[col].fillna(0).astype(int)

    panel["positive_rate"] = panel["positive_count"] / panel["review_count"].replace(0, np.nan)
    panel["negative_rate"] = panel["negative_count"] / panel["review_count"].replace(0, np.nan)

    # 2. 聚合每日公告数量和重大公告数量，可作为控制变量/描述变量
    if not ann.empty and {"appid", "game", "date"}.issubset(ann.columns):
        ann_daily = (
            ann.groupby(["appid", "game", "date"], as_index=False)
            .agg(
                announcement_count=("gid", "count"),
                major_announcement_count=("is_major_event", "sum"),
            )
        )
        # 按类型计数
        if "announce_type" in ann.columns:
            type_counts = (
                ann.assign(value=1)
                .pivot_table(
                    index=["appid", "game", "date"],
                    columns="announce_type",
                    values="value",
                    aggfunc="sum",
                    fill_value=0,
                )
                .reset_index()
            )
            type_counts.columns = [
                c if c in ["appid", "game", "date"] else f"ann_type_{c}"
                for c in type_counts.columns
            ]
            ann_daily = ann_daily.merge(type_counts, on=["appid", "game", "date"], how="left")

        panel = panel.merge(ann_daily, on=["appid", "game", "date"], how="left")
    else:
        panel["announcement_count"] = 0
        panel["major_announcement_count"] = 0

    for c in panel.columns:
        if c.startswith("ann_type_") or c in ["announcement_count", "major_announcement_count"]:
            panel[c] = panel[c].fillna(0).astype(int)

    # 3. 根据 event_id 构造事件面板
    all_event_panels = []

    for _, ev in events.iterrows():
        event_id = ev["event_id"]
        event_date = pd.to_datetime(ev["event_date"])
        treated_appid = int(ev["treated_appid"])
        pre_days = int(ev.get("pre_days", 21))
        post_days = int(ev.get("post_days", 14))
        start = event_date - pd.Timedelta(days=pre_days)
        end = event_date + pd.Timedelta(days=post_days)

        relevant_games = games[games["event_id"] == event_id].copy()
        appids = set(relevant_games["appid"].astype(int))

        sub = panel[panel["appid"].astype(int).isin(appids)].copy()
        sub["date_dt"] = pd.to_datetime(sub["date"])
        sub = sub[(sub["date_dt"] >= start) & (sub["date_dt"] <= end)].copy()

        sub["event_id"] = event_id
        sub["event_date"] = event_date.strftime("%Y-%m-%d")
        sub["rel_day"] = (sub["date_dt"] - event_date).dt.days
        sub["treated"] = (sub["appid"].astype(int) == treated_appid).astype(int)
        sub["post"] = (sub["rel_day"] >= 0).astype(int)
        sub["treat_post"] = sub["treated"] * sub["post"]

        sub["group"] = sub["appid"].map(
            relevant_games.set_index("appid")["group"].to_dict()
        )

        # 变换变量
        for src, dst in [
            ("daily_peak_players", "log_peak_players"),
            ("daily_avg_players", "log_avg_players"),
            ("review_count", "log_review_count"),
        ]:
            if src in sub.columns:
                sub[dst] = np.log1p(pd.to_numeric(sub[src], errors="coerce"))

        sub = sub.drop(columns=["date_dt"])
        all_event_panels.append(sub)

    event_panel = pd.concat(all_event_panels, ignore_index=True)
    event_panel = event_panel.sort_values(["event_id", "appid", "date"]).reset_index(drop=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    event_panel.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved: {args.output}")
    print(event_panel.head())
    print()
    print("Rows by game:")
    print(event_panel.groupby(["event_id", "appid", "game", "treated"]).size())


if __name__ == "__main__":
    main()
