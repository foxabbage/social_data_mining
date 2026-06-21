import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


OUTCOMES = [
    ("daily_peak_players", "Daily Peak Players"),
    ("daily_avg_players", "Daily Average Players"),
    ("review_count", "Review Count"),
    ("positive_rate", "Positive Rate"),
    ("log_peak_players", "Log Peak Players"),
    ("log_review_count", "Log Review Count"),
]


def plot_one(panel: pd.DataFrame, outcome: str, ylabel: str, outdir: Path) -> None:
    if outcome not in panel.columns:
        print(f"[SKIP] {outcome} not in panel")
        return

    plot_df = (
        panel.groupby(["event_id", "rel_day", "treated"], as_index=False)[outcome]
        .mean()
    )

    for event_id, sub_event in plot_df.groupby("event_id"):
        plt.figure(figsize=(8, 5))

        for tv, label in [(1, "Treated"), (0, "Control Mean")]:
            sub = sub_event[sub_event["treated"] == tv].sort_values("rel_day")
            if sub.empty:
                continue
            plt.plot(sub["rel_day"], sub[outcome], marker="o", label=label)

        plt.axvline(0, linestyle="--")
        plt.xlabel("Days relative to announcement")
        plt.ylabel(ylabel)
        plt.title(f"{event_id}: {ylabel}")
        plt.legend()
        plt.tight_layout()

        safe = outcome.replace("/", "_")
        path = outdir / f"{event_id}_{safe}.png"
        plt.savefig(path, dpi=300)
        plt.close()
        print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default="data/event_panel.csv")
    parser.add_argument("--outdir", default="output/figures")
    args = parser.parse_args()

    panel = pd.read_csv(args.panel)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for outcome, ylabel in OUTCOMES:
        plot_one(panel, outcome, ylabel, outdir)


if __name__ == "__main__":
    main()
