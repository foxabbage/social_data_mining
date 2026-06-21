#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch DID / SDID-like event analysis from labeled Steam announcements,
with optional daily review-count / positive-rate outcomes.

Core use case
-------------
1. Use labeled announcements as candidate events.
2. For each event, construct a short daily panel window from:
   - players_daily.csv
   - optional reviews_daily.csv
3. Run DID and SDID-like synthetic-control analysis for each event/outcome.
4. Compare significance across announcement importance/type by drawing -log10(p) boxplots.
5. Optionally exclude contaminated controls that have their own major announcements in the same event window.

Required input
--------------
players_daily.csv columns:
    appid, game, date, daily_peak_players, daily_avg_players

announcements_labeled.csv columns, flexible naming supported:
    appid, game, date, title, gid,
    importance,
    is_major_event,
    type OR announce_type OR category OR prelim_type

Optional input
--------------
reviews_daily.csv columns:
    appid, game, date,
    review_count, positive_count, negative_count,
    positive_rate, negative_rate

If positive_rate / negative_rate do not exist, they are calculated from counts.

Recommended command
-------------------
python src/09_batch_event_did_sdid_with_reviews.py \
  --players data/players_daily.csv \
  --reviews data/reviews_daily.csv \
  --announcements data/announcements_labeled.csv \
  --outdir output/batch_event_analysis_with_reviews \
  --pre-days 21 \
  --post-days 14 \
  --min-importance 2 \
  --exclude-contaminated-controls \
  --outcomes log_peak_players,log_avg_players,log_review_count,positive_rate_laplace
"""

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.optimize import minimize


DEFAULT_OUTCOMES = [
    "log_peak_players",
    "log_avg_players",
    "log_review_count",
    "positive_rate_laplace",
]

VALID_TYPES = [
    "content_update",
    "fix_update",
    "balance_update",
    "commercial",
    "event",
    "roadmap_or_apology",
    "technical_issue",
    "community",
    "other",
]


# -----------------------------------------------------------------------------
# Loading and cleaning
# -----------------------------------------------------------------------------

def normalize_date_col(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    df = df.copy()
    df[col] = pd.to_datetime(df[col], errors="coerce")
    df = df.dropna(subset=[col])
    df[col] = df[col].dt.strftime("%Y-%m-%d")
    return df


def choose_event_type_column(ann: pd.DataFrame) -> str:
    """
    Some earlier scripts may store the LLM output in column `type`, while
    `announce_type` can be all `other`. This function chooses the most useful
    type column automatically.
    """
    candidates = ["type"]
    best_col = None
    best_score = -1

    for col in candidates:
        if col not in ann.columns:
            continue
        s = ann[col].fillna("other").astype(str)
        non_other = (s != "other").sum()
        nunique = s.nunique(dropna=True)
        score = non_other * 10 + nunique
        if score > best_score:
            best_col = col
            best_score = score

    if best_col is None:
        ann["__event_type"] = "other"
        return "__event_type"

    return best_col


def prepare_announcements(
    path: str,
    type_col: str = "auto",
    min_importance: int = 2,
    major_only: bool = False,
) -> Tuple[pd.DataFrame, str]:
    ann = pd.read_csv(path)
    required = {"appid", "game", "date"}
    missing = required - set(ann.columns)
    if missing:
        raise ValueError(f"announcements file missing columns: {missing}")

    ann = normalize_date_col(ann, "date")
    ann["appid"] = ann["appid"].astype(int)

    if "title" not in ann.columns:
        ann["title"] = ""
    if "gid" not in ann.columns:
        ann["gid"] = ann.index.astype(str)

    if "importance" not in ann.columns:
        ann["importance"] = 1
    ann["importance"] = pd.to_numeric(ann["importance"], errors="coerce").fillna(1).astype(int)

    if "is_major_event" not in ann.columns:
        ann["is_major_event"] = (ann["importance"] >= 3).astype(int)
    ann["is_major_event"] = pd.to_numeric(ann["is_major_event"], errors="coerce").fillna(0).astype(int)

    if type_col == "auto":
        chosen = choose_event_type_column(ann)
    else:
        if type_col not in ann.columns:
            raise ValueError(f"type_col={type_col} not in announcements columns")
        chosen = type_col

    ann["event_type"] = ann[chosen].fillna("other").astype(str)
    # Keep unknown labels rather than forcing them all to other, but normalize empty.
    ann.loc[ann["event_type"].str.strip() == "", "event_type"] = "other"

    ann["gid_str"] = ann["gid"].astype(str)
    ann["event_id"] = (
        ann["appid"].astype(str)
        + "_"
        + ann["date"].astype(str).str.replace("-", "", regex=False)
        + "_"
        + ann["gid_str"].str[-8:]
    )

    if major_only:
        events = ann[ann["is_major_event"] == 1].copy()
    else:
        events = ann[ann["importance"] >= min_importance].copy()

    events = events.sort_values(["date", "appid", "importance"], ascending=[True, True, False])
    return events.reset_index(drop=True), chosen


def prepare_players(path: str) -> pd.DataFrame:
    players = pd.read_csv(path)
    required = {"appid", "game", "date"}
    missing = required - set(players.columns)
    if missing:
        raise ValueError(f"players file missing columns: {missing}")

    players = normalize_date_col(players, "date")
    players["appid"] = players["appid"].astype(int)

    if "daily_peak_players" not in players.columns:
        raise ValueError("players file must contain daily_peak_players")

    players["daily_peak_players"] = pd.to_numeric(players["daily_peak_players"], errors="coerce")

    if "daily_avg_players" in players.columns:
        players["daily_avg_players"] = pd.to_numeric(players["daily_avg_players"], errors="coerce")
    else:
        players["daily_avg_players"] = np.nan

    players["log_peak_players"] = np.log1p(players["daily_peak_players"])
    players["log_avg_players"] = np.log1p(players["daily_avg_players"])

    return players.sort_values(["appid", "date"]).reset_index(drop=True)


def prepare_reviews(path: Optional[str], rate_min_reviews: int = 1) -> Optional[pd.DataFrame]:
    """
    Load daily review aggregates and create robust outcomes.

    positive_rate_observed:
        positive_count / review_count, NaN when review_count == 0.
    positive_rate_laplace:
        (positive_count + 1) / (review_count + 2), always defined.
        Useful for SDID-like estimation when some days have zero reviews.
    positive_rate:
        observed positive rate, but set to NaN if review_count < rate_min_reviews.
    """
    if path is None or str(path).strip() == "":
        return None

    p = Path(path)
    if not p.exists():
        print(f"[WARN] reviews file not found, skip review outcomes: {p}")
        return None

    reviews = pd.read_csv(p)
    required = {"appid", "game", "date"}
    missing = required - set(reviews.columns)
    if missing:
        raise ValueError(f"reviews file missing columns: {missing}")

    reviews = normalize_date_col(reviews, "date")
    reviews["appid"] = reviews["appid"].astype(int)

    for col in ["review_count", "positive_count", "negative_count"]:
        if col not in reviews.columns:
            reviews[col] = 0
        reviews[col] = pd.to_numeric(reviews[col], errors="coerce").fillna(0).astype(int)

    # If only rates exist but not counts, this script cannot reconstruct counts.
    # The current collection script produces counts, so this should be fine.
    reviews["positive_rate_observed"] = reviews["positive_count"] / reviews["review_count"].replace(0, np.nan)
    reviews["negative_rate_observed"] = reviews["negative_count"] / reviews["review_count"].replace(0, np.nan)

    if "positive_rate" in reviews.columns:
        reviews["positive_rate"] = pd.to_numeric(reviews["positive_rate"], errors="coerce")
        reviews.loc[reviews["review_count"] < rate_min_reviews, "positive_rate"] = np.nan
    else:
        reviews["positive_rate"] = reviews["positive_rate_observed"]
        reviews.loc[reviews["review_count"] < rate_min_reviews, "positive_rate"] = np.nan

    if "negative_rate" in reviews.columns:
        reviews["negative_rate"] = pd.to_numeric(reviews["negative_rate"], errors="coerce")
        reviews.loc[reviews["review_count"] < rate_min_reviews, "negative_rate"] = np.nan
    else:
        reviews["negative_rate"] = reviews["negative_rate_observed"]
        reviews.loc[reviews["review_count"] < rate_min_reviews, "negative_rate"] = np.nan

    reviews["positive_rate_laplace"] = (reviews["positive_count"] + 1) / (reviews["review_count"] + 2)
    reviews["negative_rate_laplace"] = (reviews["negative_count"] + 1) / (reviews["review_count"] + 2)
    reviews["log_review_count"] = np.log1p(reviews["review_count"])
    reviews["log_positive_count"] = np.log1p(reviews["positive_count"])
    reviews["log_negative_count"] = np.log1p(reviews["negative_count"])

    keep = [
        "appid", "game", "date",
        "review_count", "positive_count", "negative_count",
        "positive_rate", "negative_rate",
        "positive_rate_observed", "negative_rate_observed",
        "positive_rate_laplace", "negative_rate_laplace",
        "log_review_count", "log_positive_count", "log_negative_count",
    ]
    return reviews[[c for c in keep if c in reviews.columns]].sort_values(["appid", "date"]).reset_index(drop=True)


def merge_players_reviews(players: pd.DataFrame, reviews: Optional[pd.DataFrame]) -> pd.DataFrame:
    if reviews is None:
        return players.copy()

    data = players.merge(reviews, on=["appid", "game", "date"], how="left")

    # Fill count variables with zero; keep observed rates as NaN if no reviews.
    for col in ["review_count", "positive_count", "negative_count"]:
        if col in data.columns:
            data[col] = data[col].fillna(0).astype(int)

    for col in ["log_review_count", "log_positive_count", "log_negative_count"]:
        if col in data.columns:
            data[col] = data[col].fillna(0.0)

    # Laplace rates are well-defined even when no reviews.
    if "positive_rate_laplace" in data.columns:
        data["positive_rate_laplace"] = data["positive_rate_laplace"].fillna(0.5)
    if "negative_rate_laplace" in data.columns:
        data["negative_rate_laplace"] = data["negative_rate_laplace"].fillna(0.5)

    return data


# -----------------------------------------------------------------------------
# Event-window construction and contamination exclusion
# -----------------------------------------------------------------------------

def get_contaminated_controls(
    ann_all: pd.DataFrame,
    control_appids: List[int],
    event_date: pd.Timestamp,
    pre_days: int,
    post_days: int,
    contamination_importance: int = 3,
    major_only_contamination: bool = True,
) -> Dict[int, List[str]]:
    start = event_date - pd.Timedelta(days=pre_days)
    end = event_date + pd.Timedelta(days=post_days)

    ann = ann_all.copy()
    ann["date_dt"] = pd.to_datetime(ann["date"], errors="coerce")
    ann = ann[
        ann["appid"].isin(control_appids)
        & (ann["date_dt"] >= start)
        & (ann["date_dt"] <= end)
    ].copy()

    if major_only_contamination:
        ann = ann[ann["is_major_event"] == 1]
    else:
        ann = ann[ann["importance"] >= contamination_importance]

    result: Dict[int, List[str]] = {}
    for appid, g in ann.groupby("appid"):
        texts = []
        for _, r in g.iterrows():
            texts.append(f"{r['date']} | imp={r.get('importance', '')} | {str(r.get('title', ''))[:120]}")
        result[int(appid)] = texts
    return result


def build_event_panel(
    data: pd.DataFrame,
    ann_all: pd.DataFrame,
    event_row: pd.Series,
    pre_days: int,
    post_days: int,
    exclude_contaminated_controls: bool,
    min_controls: int,
    min_coverage: float,
    contamination_importance: int,
) -> Tuple[Optional[pd.DataFrame], Dict]:
    treated_appid = int(event_row["appid"])
    event_date = pd.to_datetime(event_row["date"])
    start = event_date - pd.Timedelta(days=pre_days)
    end = event_date + pd.Timedelta(days=post_days)
    expected_days = pre_days + post_days + 1

    all_appids = sorted(data["appid"].unique().astype(int).tolist())
    control_appids = [a for a in all_appids if a != treated_appid]

    contaminated: Dict[int, List[str]] = {}
    if exclude_contaminated_controls:
        contaminated = get_contaminated_controls(
            ann_all=ann_all,
            control_appids=control_appids,
            event_date=event_date,
            pre_days=pre_days,
            post_days=post_days,
            contamination_importance=contamination_importance,
            major_only_contamination=True,
        )
        control_appids = [a for a in control_appids if a not in contaminated]

    use_appids = [treated_appid] + control_appids

    panel = data[data["appid"].isin(use_appids)].copy()
    panel["date_dt"] = pd.to_datetime(panel["date"], errors="coerce")
    panel = panel[(panel["date_dt"] >= start) & (panel["date_dt"] <= end)].copy()

    coverage = panel.groupby("appid")["date"].nunique() / expected_days
    good_appids = coverage[coverage >= min_coverage].index.astype(int).tolist()

    if treated_appid not in good_appids:
        return None, {
            "skip_reason": "treated_insufficient_coverage",
            "n_controls": 0,
            "controls_used": "[]",
            "controls_excluded_contaminated": json.dumps(contaminated, ensure_ascii=False),
        }

    control_appids = [a for a in control_appids if a in good_appids]
    if len(control_appids) < min_controls:
        return None, {
            "skip_reason": f"too_few_controls_after_filter: {len(control_appids)} < {min_controls}",
            "n_controls": len(control_appids),
            "controls_used": json.dumps(control_appids),
            "controls_excluded_contaminated": json.dumps(contaminated, ensure_ascii=False),
        }

    panel = panel[panel["appid"].isin([treated_appid] + control_appids)].copy()
    panel["event_id"] = event_row["event_id"]
    panel["event_date"] = event_date.strftime("%Y-%m-%d")
    panel["rel_day"] = (panel["date_dt"] - event_date).dt.days
    panel["treated"] = (panel["appid"] == treated_appid).astype(int)
    panel["post"] = (panel["rel_day"] >= 0).astype(int)
    panel["treat_post"] = panel["treated"] * panel["post"]
    panel = panel.drop(columns=["date_dt"])

    meta = {
        "skip_reason": "",
        "n_controls": len(control_appids),
        "controls_used": json.dumps(control_appids),
        "controls_excluded_contaminated": json.dumps(contaminated, ensure_ascii=False),
    }
    return panel, meta


# -----------------------------------------------------------------------------
# DID and SDID-like estimation
# -----------------------------------------------------------------------------

def safe_neglog10(p: float) -> float:
    if p is None or pd.isna(p):
        return np.nan
    p = max(float(p), 1e-300)
    return -math.log10(p)


def run_did(panel: pd.DataFrame, outcome: str) -> Dict:
    df = panel.dropna(subset=[outcome, "treat_post", "appid", "date"]).copy()
    if df.empty or df["treated"].nunique() < 2:
        return {
            "method": "did",
            "outcome": outcome,
            "effect": np.nan,
            "stderr": np.nan,
            "pvalue": np.nan,
            "neglog10_p": np.nan,
            "note": "empty_or_no_controls",
        }

    try:
        model = smf.ols(f"{outcome} ~ treat_post + C(appid) + C(date)", data=df).fit(cov_type="HC1")
        coef = model.params.get("treat_post", np.nan)
        stderr = model.bse.get("treat_post", np.nan)
        pvalue = model.pvalues.get("treat_post", np.nan)
        return {
            "method": "did",
            "outcome": outcome,
            "effect": coef,
            "stderr": stderr,
            "pvalue": pvalue,
            "neglog10_p": safe_neglog10(pvalue),
            "nobs": int(model.nobs),
            "note": "",
        }
    except Exception as e:
        return {
            "method": "did",
            "outcome": outcome,
            "effect": np.nan,
            "stderr": np.nan,
            "pvalue": np.nan,
            "neglog10_p": np.nan,
            "nobs": len(df),
            "note": str(e),
        }


def simplex_weights(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> Optional[np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X = X[ok]
    y = y[ok]

    if len(y) < 3 or X.shape[1] < 2:
        return None

    n = X.shape[1]
    w0 = np.ones(n) / n

    def obj(w):
        pred = X @ w
        return np.mean((y - pred) ** 2) + ridge * np.sum(w ** 2)

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    bounds = [(0, 1)] * n
    res = minimize(obj, w0, bounds=bounds, constraints=constraints, method="SLSQP")
    if not res.success:
        return w0
    return res.x


def sdid_like_att_for_treated(wide: pd.DataFrame, treated_appid: int) -> Optional[Dict]:
    if treated_appid not in wide.columns:
        return None

    control_cols = [c for c in wide.columns if c != treated_appid]
    if len(control_cols) < 2:
        return None

    pre = wide.loc[wide.index < 0].copy()
    post = wide.loc[wide.index >= 0].copy()
    if pre.shape[0] < 3 or post.shape[0] < 1:
        return None

    cols = [treated_appid] + control_cols
    sub = pd.concat([pre[cols], post[cols]], axis=0)
    good_cols = [c for c in cols if sub[c].notna().all()]
    if treated_appid not in good_cols:
        return None

    control_cols = [c for c in good_cols if c != treated_appid]
    if len(control_cols) < 2:
        return None

    pre = pre[[treated_appid] + control_cols]
    post = post[[treated_appid] + control_cols]

    X_pre = pre[control_cols].values
    y_pre = pre[treated_appid].values
    omega = simplex_weights(X_pre, y_pre)
    if omega is None:
        return None

    X_time = pre[control_cols].T.values
    y_time = post[control_cols].mean(axis=0).values
    lam = simplex_weights(X_time, y_time)
    if lam is None:
        lam = np.ones(pre.shape[0]) / pre.shape[0]

    treated_post_avg = post[treated_appid].mean()
    control_post_avg = float(np.dot(omega, post[control_cols].mean(axis=0).values))
    treated_pre_weighted = float(np.dot(lam, pre[treated_appid].values))
    control_pre_by_time = pre[control_cols].values @ omega
    control_pre_weighted = float(np.dot(lam, control_pre_by_time))
    att = (treated_post_avg - control_post_avg) - (treated_pre_weighted - control_pre_weighted)

    return {
        "att": float(att),
        "treated_post_avg": float(treated_post_avg),
        "control_post_avg": float(control_post_avg),
        "treated_pre_weighted": float(treated_pre_weighted),
        "control_pre_weighted": float(control_pre_weighted),
        "control_cols": control_cols,
        "omega": omega,
        "lambda": lam,
    }


def run_sdid_like_with_placebo(panel: pd.DataFrame, outcome: str) -> Tuple[Dict, Optional[pd.DataFrame]]:
    df = panel.dropna(subset=[outcome]).copy()
    if df.empty:
        return {
            "method": "sdid_like",
            "outcome": outcome,
            "effect": np.nan,
            "pvalue": np.nan,
            "neglog10_p": np.nan,
            "note": "empty",
        }, None

    treated_units = df.loc[df["treated"] == 1, "appid"].unique().astype(int).tolist()
    if len(treated_units) != 1:
        return {
            "method": "sdid_like",
            "outcome": outcome,
            "effect": np.nan,
            "pvalue": np.nan,
            "neglog10_p": np.nan,
            "note": "need_exactly_one_treated",
        }, None

    treated = treated_units[0]
    wide = df.pivot_table(index="rel_day", columns="appid", values=outcome, aggfunc="mean")

    real = sdid_like_att_for_treated(wide, treated)
    if real is None:
        return {
            "method": "sdid_like",
            "outcome": outcome,
            "effect": np.nan,
            "pvalue": np.nan,
            "neglog10_p": np.nan,
            "note": "sdid_failed",
        }, None

    real_att = real["att"]

    placebo_rows = []
    control_cols = [c for c in wide.columns if c != treated]
    for pseudo in control_cols:
        placebo_wide = wide[[c for c in wide.columns if c != treated]].copy()
        pseudo_res = sdid_like_att_for_treated(placebo_wide, int(pseudo))
        if pseudo_res is None:
            continue
        placebo_rows.append({"pseudo_treated_appid": int(pseudo), "placebo_att": pseudo_res["att"]})

    if len(placebo_rows) == 0:
        pvalue = np.nan
        note = "no_placebo_available"
    else:
        placebo_att = np.array([r["placebo_att"] for r in placebo_rows], dtype=float)
        pvalue = (1 + np.sum(np.abs(placebo_att) >= abs(real_att))) / (1 + len(placebo_att))
        note = "placebo_pvalue"

    weights_df = pd.DataFrame({
        "control_appid": real["control_cols"],
        "omega": real["omega"],
    })

    return {
        "method": "sdid_like",
        "outcome": outcome,
        "effect": real_att,
        "stderr": np.nan,
        "pvalue": pvalue,
        "neglog10_p": safe_neglog10(pvalue),
        "n_placebo": len(placebo_rows),
        "note": note,
        "treated_post_avg": real["treated_post_avg"],
        "control_post_avg": real["control_post_avg"],
        "treated_pre_weighted": real["treated_pre_weighted"],
        "control_pre_weighted": real["control_pre_weighted"],
    }, weights_df


# -----------------------------------------------------------------------------
# Visualization and summaries
# -----------------------------------------------------------------------------

def boxplot_metric(df: pd.DataFrame, metric: str, group_col: str, outdir: Path, ylabel: str, hlines: Optional[List[Tuple[float, str]]] = None) -> None:
    plot_df = df.dropna(subset=[metric, group_col, "method", "outcome"]).copy()
    if plot_df.empty:
        print(f"[SKIP] no data for {metric} boxplot by {group_col}")
        return

    for outcome in sorted(plot_df["outcome"].unique()):
        for method in sorted(plot_df["method"].unique()):
            sub = plot_df[(plot_df["outcome"] == outcome) & (plot_df["method"] == method)].copy()
            groups = [g for g in sorted(sub[group_col].dropna().unique(), key=lambda x: str(x))]

            data = [sub.loc[sub[group_col] == g, metric].values for g in groups]
            labels = [str(g) for g, d in zip(groups, data) if len(d) > 0]
            data = [d for d in data if len(d) > 0]

            if len(data) < 2:
                continue

            plt.figure(figsize=(max(8, len(labels) * 1.4), 5))
            plt.boxplot(data, tick_labels=labels, showmeans=True)

            if hlines:
                for y, style in hlines:
                    plt.axhline(y, linestyle=style, linewidth=1)

            if metric == "effect":
                plt.axhline(0, linestyle="--", linewidth=1)

            plt.ylabel(ylabel)
            plt.xlabel(group_col)
            plt.title(f"{method.upper()} {ylabel} by {group_col}: {outcome}")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()

            safe_outcome = outcome.replace("/", "_")
            path = outdir / f"box_{metric}_by_{group_col}_{method}_{safe_outcome}.png"
            plt.savefig(path, dpi=300)
            plt.close()
            print(f"Saved: {path}")


def make_group_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_col in ["importance", "event_type"]:
        if group_col not in results.columns:
            continue

        for keys, g in results.groupby([group_col, "method", "outcome"], dropna=False):
            group_value, method, outcome = keys
            rows.append({
                "group_col": group_col,
                "group_value": group_value,
                "method": method,
                "outcome": outcome,
                "n": len(g),
                "mean_effect": g["effect"].mean(),
                "median_effect": g["effect"].median(),
                "mean_neglog10_p": g["neglog10_p"].mean(),
                "median_neglog10_p": g["neglog10_p"].median(),
                "share_p_lt_0_10": (g["pvalue"] < 0.10).mean(),
                "share_p_lt_0_05": (g["pvalue"] < 0.05).mean(),
            })
    return pd.DataFrame(rows)


def plot_one_major_event(data: pd.DataFrame, event_row: pd.Series, pre_days: int, post_days: int, outdir: Path) -> None:
    appid = int(event_row["appid"])
    event_date = pd.to_datetime(event_row["date"])
    start = event_date - pd.Timedelta(days=pre_days)
    end = event_date + pd.Timedelta(days=post_days)

    sub = data[data["appid"] == appid].copy()
    sub["date_dt"] = pd.to_datetime(sub["date"])
    sub = sub[(sub["date_dt"] >= start) & (sub["date_dt"] <= end)].copy()
    sub["rel_day"] = (sub["date_dt"] - event_date).dt.days

    outcomes = [
        ("daily_peak_players", "Daily Peak Players"),
        ("daily_avg_players", "Daily Average Players"),
        ("review_count", "Review Count"),
        ("positive_rate_laplace", "Positive Rate, Laplace-smoothed"),
        ("positive_rate", "Positive Rate, observed"),
    ]

    for outcome, ylabel in outcomes:
        if outcome not in sub.columns or sub[outcome].notna().sum() == 0:
            continue

        plt.figure(figsize=(8, 5))
        plt.plot(sub["rel_day"], sub[outcome], marker="o")
        plt.axvline(0, linestyle="--")
        plt.xlabel("Days relative to announcement")
        plt.ylabel(ylabel)
        title = str(event_row.get("title", ""))[:70]
        plt.title(f"{event_row.get('game', '')}: {title}")
        plt.tight_layout()

        path = outdir / f"single_event_{appid}_{event_date.strftime('%Y%m%d')}_{outcome}.png"
        plt.savefig(path, dpi=300)
        plt.close()
        print(f"Saved: {path}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--players", default="data/players_daily.csv")
    parser.add_argument("--reviews", default=None, help="Optional data/reviews_daily.csv")
    parser.add_argument("--announcements", default="data/announcements_labeled.csv")
    parser.add_argument("--outdir", default="output/batch_event_analysis_with_reviews")
    parser.add_argument("--type-col", default="auto")
    parser.add_argument("--pre-days", type=int, default=21)
    parser.add_argument("--post-days", type=int, default=14)
    parser.add_argument("--min-importance", type=int, default=2)
    parser.add_argument("--major-only", action="store_true")
    parser.add_argument("--min-controls", type=int, default=3)
    parser.add_argument("--min-coverage", type=float, default=0.90)
    parser.add_argument("--exclude-contaminated-controls", action="store_true")
    parser.add_argument("--contamination-importance", type=int, default=3)
    parser.add_argument("--outcomes", default=",".join(DEFAULT_OUTCOMES))
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--event-start", default=None)
    parser.add_argument("--event-end", default=None)
    parser.add_argument("--plot-single-major", action="store_true")
    parser.add_argument("--rate-min-reviews", type=int, default=1, help="Observed positive_rate is NaN if daily reviews < this threshold")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    outdir = Path(args.outdir)
    figdir = outdir / "figures"
    tabledir = outdir / "tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabledir.mkdir(parents=True, exist_ok=True)

    players = prepare_players(args.players)
    reviews = prepare_reviews(args.reviews, rate_min_reviews=args.rate_min_reviews)
    data = merge_players_reviews(players, reviews)

    events, chosen_type_col = prepare_announcements(
        args.announcements,
        type_col=args.type_col,
        min_importance=args.min_importance,
        major_only=args.major_only,
    )

    ann_all, _ = prepare_announcements(
        args.announcements,
        type_col=args.type_col,
        min_importance=1,
        major_only=False,
    )

    appids_with_data = set(data["appid"].unique().astype(int))
    events = events[events["appid"].isin(appids_with_data)].copy()

    if args.event_start:
        events = events[pd.to_datetime(events["date"]) >= pd.to_datetime(args.event_start)]
    if args.event_end:
        events = events[pd.to_datetime(events["date"]) <= pd.to_datetime(args.event_end)]
    if args.max_events:
        events = events.sort_values(["importance", "date"], ascending=[False, True]).head(args.max_events)

    events = events.reset_index(drop=True)
    events.to_csv(tabledir / "event_candidates_used.csv", index=False, encoding="utf-8-sig")

    print(f"Chosen type column: {chosen_type_col}")
    print(f"Candidate events with data: {len(events)}")
    if len(events) > 0:
        cols = ["event_id", "appid", "game", "date", "title", "event_type", "importance", "is_major_event"]
        print(events[[c for c in cols if c in events.columns]].head(20).to_string(index=False))

    outcomes = [x.strip() for x in args.outcomes.split(",") if x.strip()]
    existing_outcomes = [o for o in outcomes if o in data.columns]
    missing_outcomes = [o for o in outcomes if o not in data.columns]
    if missing_outcomes:
        print(f"[WARN] Outcomes not available and will be skipped: {missing_outcomes}")
    outcomes = existing_outcomes

    results = []
    skipped = []
    weights_rows = []

    if args.plot_single_major and len(events) > 0:
        major_for_plot = events.sort_values(
            ["is_major_event", "importance", "date"],
            ascending=[False, False, True],
        ).iloc[0]
        plot_one_major_event(data, major_for_plot, args.pre_days, args.post_days, figdir)

    for i, ev in events.iterrows():
        panel, meta = build_event_panel(
            data=data,
            ann_all=ann_all,
            event_row=ev,
            pre_days=args.pre_days,
            post_days=args.post_days,
            exclude_contaminated_controls=args.exclude_contaminated_controls,
            min_controls=args.min_controls,
            min_coverage=args.min_coverage,
            contamination_importance=args.contamination_importance,
        )

        base_meta = {
            "event_id": ev["event_id"],
            "treated_appid": int(ev["appid"]),
            "treated_game": ev["game"],
            "event_date": ev["date"],
            "event_title": ev.get("title", ""),
            "event_type": ev.get("event_type", "other"),
            "importance": int(ev.get("importance", 1)),
            "is_major_event": int(ev.get("is_major_event", 0)),
            "pre_days": args.pre_days,
            "post_days": args.post_days,
            **meta,
        }

        if panel is None:
            skipped.append(base_meta)
            print(f"[SKIP] {base_meta['event_date']} {base_meta['treated_game']} | {base_meta['event_title'][:60]} | {base_meta['skip_reason']}")
            continue

        print(f"[RUN] {i + 1}/{len(events)} {base_meta['event_date']} {base_meta['treated_game']} | {base_meta['event_title'][:60]} | controls={meta['n_controls']}")

        for outcome in outcomes:
            did = run_did(panel, outcome)
            results.append({**base_meta, **did})

            sdid, weights = run_sdid_like_with_placebo(panel, outcome)
            results.append({**base_meta, **sdid})

            if weights is not None:
                weights["event_id"] = ev["event_id"]
                weights["outcome"] = outcome
                weights_rows.append(weights)

    results_df = pd.DataFrame(results)
    skipped_df = pd.DataFrame(skipped)

    results_path = tabledir / "batch_event_did_sdid_results.csv"
    skipped_path = tabledir / "batch_event_skipped.csv"
    results_df.to_csv(results_path, index=False, encoding="utf-8-sig")
    skipped_df.to_csv(skipped_path, index=False, encoding="utf-8-sig")

    print(f"Saved: {results_path}")
    print(f"Saved: {skipped_path}")

    if weights_rows:
        weights_df = pd.concat(weights_rows, ignore_index=True)
        weights_df.to_csv(tabledir / "sdid_like_unit_weights.csv", index=False, encoding="utf-8-sig")

    if not results_df.empty:
        summary = make_group_summary(results_df)
        summary_path = tabledir / "group_neglogp_summary.csv"
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"Saved: {summary_path}")

        hlines = [(-math.log10(0.05), "--"), (-math.log10(0.10), ":")]
        boxplot_metric(results_df, "neglog10_p", "importance", figdir, r"$-\log_{10}(p)$", hlines=hlines)
        boxplot_metric(results_df, "neglog10_p", "event_type", figdir, r"$-\log_{10}(p)$", hlines=hlines)
        boxplot_metric(results_df, "effect", "importance", figdir, "Effect estimate")
        boxplot_metric(results_df, "effect", "event_type", figdir, "Effect estimate")

        print("\nGroup summary preview:")
        print(summary.head(30).to_string(index=False))

    print("\nDone.")


if __name__ == "__main__":
    main()
