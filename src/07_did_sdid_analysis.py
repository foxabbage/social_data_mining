import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize
import matplotlib.pyplot as plt


DEFAULT_OUTCOMES = [
    "log_peak_players",
    "log_avg_players",
    "log_review_count",
    "positive_rate",
    "negative_rate",
]


def run_did(panel: pd.DataFrame, outcome: str) -> dict:
    df = panel.dropna(subset=[outcome, "treat_post", "appid", "date"]).copy()
    if df.empty or df["treated"].nunique() < 2:
        return {
            "outcome": outcome,
            "coef": np.nan,
            "stderr": np.nan,
            "pvalue": np.nan,
            "nobs": 0,
            "note": "empty or no controls",
        }

    # 游戏固定效应 + 日期固定效应
    formula = f"{outcome} ~ treat_post + C(appid) + C(date)"
    try:
        model = smf.ols(formula, data=df).fit(cov_type="HC1")
        return {
            "outcome": outcome,
            "coef": model.params.get("treat_post", np.nan),
            "stderr": model.bse.get("treat_post", np.nan),
            "pvalue": model.pvalues.get("treat_post", np.nan),
            "nobs": int(model.nobs),
            "note": "",
        }
    except Exception as e:
        return {
            "outcome": outcome,
            "coef": np.nan,
            "stderr": np.nan,
            "pvalue": np.nan,
            "nobs": len(df),
            "note": str(e),
        }


def simplex_weights_minimize(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """
    Solve min_w mean((y - Xw)^2) + ridge*||w||^2
    s.t. w>=0, sum(w)=1.
    X shape: T x N
    y shape: T
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    n = X.shape[1]
    w0 = np.ones(n) / n

    def obj(w):
        pred = X @ w
        return np.nanmean((y - pred) ** 2) + ridge * np.sum(w ** 2)

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}
    bounds = [(0, 1)] * n
    res = minimize(obj, w0, bounds=bounds, constraints=constraints, method="SLSQP")

    if not res.success:
        print(f"[WARN] optimization failed: {res.message}")
        return w0
    return res.x


def run_sdid_like(panel: pd.DataFrame, outcome: str, outdir: Path, event_id: str) -> dict:
    """
    简化 SDID-like 估计：
    1. 用 pre-period 匹配 treated 的趋势，得到 control unit weights omega。
    2. 用 pre-period 匹配 controls 的 post 均值，得到 time weights lambda。
    3. ATT = post gap - weighted pre gap。

    这不是完整包级 SDID 实现，但足够作为课程论文中的“合成对照 / SDID 思路稳健性检验”。
    """
    df = panel.dropna(subset=[outcome]).copy()
    if df.empty:
        return {"outcome": outcome, "att": np.nan, "note": "empty"}

    treated_units = df.loc[df["treated"] == 1, "appid"].unique()
    control_units = df.loc[df["treated"] == 0, "appid"].unique()
    if len(treated_units) != 1 or len(control_units) < 2:
        return {"outcome": outcome, "att": np.nan, "note": "need 1 treated and >=2 controls"}

    treated = treated_units[0]

    pre_days = sorted(df.loc[df["rel_day"] < 0, "rel_day"].unique())
    post_days = sorted(df.loc[df["rel_day"] >= 0, "rel_day"].unique())
    if len(pre_days) < 3 or len(post_days) < 1:
        return {"outcome": outcome, "att": np.nan, "note": "not enough pre/post days"}

    wide = df.pivot_table(index="rel_day", columns="appid", values=outcome, aggfunc="mean")
    needed_cols = [treated] + list(control_units)
    wide = wide[needed_cols].dropna(axis=1, how="any")
    if treated not in wide.columns:
        return {"outcome": outcome, "att": np.nan, "note": "treated missing after pivot"}

    control_units = [c for c in wide.columns if c != treated]
    if len(control_units) < 2:
        return {"outcome": outcome, "att": np.nan, "note": "too few controls after dropping missing"}

    wide_pre = wide.loc[wide.index < 0]
    wide_post = wide.loc[wide.index >= 0]

    y_pre = wide_pre[treated].values
    X_pre = wide_pre[control_units].values
    omega = simplex_weights_minimize(X_pre, y_pre)

    # time weights lambda: match each control unit's post mean using pre outcomes
    # X_time shape: N_controls x T_pre, y_time shape: N_controls
    X_time = wide_pre[control_units].T.values
    y_time = wide_post[control_units].mean(axis=0).values
    lambda_w = simplex_weights_minimize(X_time, y_time)

    treated_post_avg = wide_post[treated].mean()
    control_post_avg = np.dot(omega, wide_post[control_units].mean(axis=0).values)

    treated_pre_weighted = np.dot(lambda_w, wide_pre[treated].values)
    control_pre_weighted = np.dot(omega, wide_pre[control_units].T.values @ lambda_w)

    att = (treated_post_avg - control_post_avg) - (treated_pre_weighted - control_pre_weighted)

    # synthetic series for plotting
    synthetic = wide[control_units].values @ omega
    plot_df = pd.DataFrame({
        "rel_day": wide.index,
        "treated": wide[treated].values,
        "synthetic_control": synthetic,
    })

    plt.figure(figsize=(8, 5))
    plt.plot(plot_df["rel_day"], plot_df["treated"], marker="o", label="Treated")
    plt.plot(plot_df["rel_day"], plot_df["synthetic_control"], marker="o", label="Synthetic Control")
    plt.axvline(0, linestyle="--")
    plt.xlabel("Days relative to announcement")
    plt.ylabel(outcome)
    plt.title(f"{event_id}: SDID-like synthetic control, {outcome}")
    plt.legend()
    plt.tight_layout()
    fig_path = outdir / "figures" / f"{event_id}_sdid_like_{outcome}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=300)
    plt.close()

    weights_df = pd.DataFrame({
        "appid": control_units,
        "omega": omega,
        "outcome": outcome,
        "event_id": event_id,
    })

    return {
        "outcome": outcome,
        "att": att,
        "treated_post_avg": treated_post_avg,
        "control_post_avg": control_post_avg,
        "treated_pre_weighted": treated_pre_weighted,
        "control_pre_weighted": control_pre_weighted,
        "n_controls": len(control_units),
        "unit_weights": weights_df,
        "figure": str(fig_path),
        "note": "sdid_like",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default="data/event_panel.csv")
    parser.add_argument("--outdir", default="output")
    parser.add_argument("--outcomes", default=",".join(DEFAULT_OUTCOMES))
    args = parser.parse_args()

    panel = pd.read_csv(args.panel)
    outdir = Path(args.outdir)
    (outdir / "tables").mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    outcomes = [x.strip() for x in args.outcomes.split(",") if x.strip()]
    did_rows = []
    sdid_rows = []
    all_weights = []

    for event_id, sub in panel.groupby("event_id"):
        print("=" * 80)
        print(f"Event: {event_id}")

        for outcome in outcomes:
            if outcome not in sub.columns:
                print(f"[SKIP] {outcome}: not in panel")
                continue

            did = run_did(sub, outcome)
            did["event_id"] = event_id
            did_rows.append(did)

            sdid = run_sdid_like(sub, outcome, outdir, event_id)
            weights = sdid.pop("unit_weights", None)
            if weights is not None:
                all_weights.append(weights)
            sdid["event_id"] = event_id
            sdid_rows.append(sdid)

    did_df = pd.DataFrame(did_rows)
    sdid_df = pd.DataFrame(sdid_rows)

    did_path = outdir / "tables" / "did_results.csv"
    sdid_path = outdir / "tables" / "sdid_results.csv"
    did_df.to_csv(did_path, index=False, encoding="utf-8-sig")
    sdid_df.to_csv(sdid_path, index=False, encoding="utf-8-sig")

    print(f"Saved: {did_path}")
    print(did_df)
    print()
    print(f"Saved: {sdid_path}")
    print(sdid_df)

    if all_weights:
        weights_df = pd.concat(all_weights, ignore_index=True)
        weights_path = outdir / "tables" / "sdid_unit_weights.csv"
        weights_df.to_csv(weights_path, index=False, encoding="utf-8-sig")
        print(f"Saved: {weights_path}")


if __name__ == "__main__":
    main()
