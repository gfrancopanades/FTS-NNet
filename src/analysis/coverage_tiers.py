#!/usr/bin/env python3
"""Table 4 and Fig. 5: the map read at coverage tiers, i.e. by the share of corridor-time it flags, not by a score threshold.

For the proposed system retrained each month (stage2/gnn_gru_t18/mlp_focal/fold_<ym>) and for the frozen model trained once
before May 2025 (fold_20250509, scored on May-September), at 1 %, 5 % and 10 % coverage:
  rule "day"    flag the top X % of each day's segment-intervals (applicable to each issued map: strictly causal)
  rule "month"  flag the top X % of the month's segment-intervals (the ranking used in Table B.3)
and a fixed-threshold rule (the threshold at the June max-F1 point, kept for every month; Table B.2).
Interval precision and recall, km·h flagged per day, incidents detected, alarm episodes per day (maximal runs of flagged 5-min
intervals on one directional segment) and their precision.
Writes <tables>/coverage_tiers.csv and <figures>/fig5_coverage_tiers.{pdf,png}. Run after paper_tables.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import BENCH, FIGURES_DIR, TABLES_DIR  # noqa: E402
from src.evaluation.plot_style import PALETTE, apply  # noqa: E402

RUN = BENCH / "stage2" / "gnn_gru_t18" / "mlp_focal"
PT = TABLES_DIR
YMS = [202505, 202506, 202507, 202508, 202509]
MON = {202505: "May", 202506: "Jun", 202507: "Jul", 202508: "Aug", 202509: "Sep"}
COV = (0.01, 0.05, 0.10)
FIG_RULE = "month"            # Fig. 5 ranks within the month, as Table B.3
COLS = ["dat", "ym", "sen", "pk", "ACCIDENT", "incident_id", "p"]


def load():
    ret = pd.concat([pd.read_parquet(RUN / f"fold_{m}" / "test.parquet", columns=COLS) for m in YMS], ignore_index=True)
    fro = pd.read_parquet(RUN / "fold_20250509" / "test.parquet", columns=COLS)
    return {"retrained monthly": ret, "frozen (trained before May)": fro}


def flag_top(df, share, by):
    """Top `share` of the rows of each group, by score (ties broken by order; scores are continuous)."""
    r = df.groupby(by)["p"].rank(ascending=False, method="first")
    n = df.groupby(by)["p"].transform("size")
    return (r <= np.ceil(share * n)).to_numpy()


def read(df, f):
    """Operational reading of one month under the flag vector f."""
    y = df["ACCIDENT"].to_numpy() == 1; days = df["dat"].dt.normalize().nunique()
    tp = int((f & y).sum()); nf = int(f.sum())
    inc_all = df.loc[y, "incident_id"].dropna().unique(); inc_hit = df.loc[f & y, "incident_id"].dropna().unique()
    g = df.loc[f, ["sen", "pk", "dat"]].assign(hit=y[f]).sort_values(["sen", "pk", "dat"])
    new = (g["sen"].diff() != 0) | (g["pk"].diff() != 0) | (g["dat"].diff() > pd.Timedelta(minutes=5))
    ep = new.cumsum().to_numpy(); n_ep = int(ep.max()) if len(ep) else 0
    ep_prec = float(g["hit"].groupby(ep).any().mean()) if n_ep else np.nan
    return dict(days=days, flagged=nf, tp=tp, positives=int(y.sum()), precision=tp / max(nf, 1), recall=tp / max(int(y.sum()), 1),
                km_h_per_day=nf / 12 / days, share_flagged=nf / len(df), incidents=len(inc_all), detected=len(inc_hit),
                episodes_per_day=n_ep / days, episode_precision=ep_prec, threshold=float(df["p"].to_numpy()[f].min()) if nf else np.nan)


def main():
    apply(); data = load(); rows = []; TABLES_DIR.mkdir(parents=True, exist_ok=True); FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for model, d in data.items():
        d = d.sort_values(["ym", "dat", "sen", "pk"], ignore_index=True); d["day"] = d["dat"].dt.normalize()
        for c in COV:
            for rule, by in (("day", "day"), ("month", "ym")):
                f = flag_top(d, c, by)
                for m in YMS:
                    k = (d["ym"] == m).to_numpy(); rows.append(dict(model=model, rule=rule, coverage=c, month=MON[m], **read(d[k], f[k])))
        # fixed-threshold rule: the threshold at the June max-F1 point, kept for every month
        thr = (float(pd.read_csv(PT / "tableB2_frozen_model.csv")["threshold"].iloc[0]) if model.startswith("frozen")
               else float(pd.read_csv(PT / "max_f1_june.csv")["threshold"].iloc[0]))
        if True:
            f = d["p"].to_numpy() >= thr
            for m in YMS:
                k = (d["ym"] == m).to_numpy(); rows.append(dict(model=model, rule=f"fixed threshold {thr:.3f}", coverage=np.nan, month=MON[m], **read(d[k], f[k])))
    t = pd.DataFrame(rows)
    # five-month pooled row of each (model, rule, coverage)
    pool = []
    for (mo, ru, cv), g in t.groupby(["model", "rule", "coverage"], dropna=False, sort=False):
        s = g[["days", "flagged", "tp", "positives", "incidents", "detected"]].sum(); n_ep = (g["episodes_per_day"] * g["days"]).sum()
        pool.append(dict(model=mo, rule=ru, coverage=cv, month="May-Sep", days=s["days"], flagged=s["flagged"], tp=s["tp"], positives=s["positives"],
                         precision=s["tp"] / s["flagged"], recall=s["tp"] / s["positives"], km_h_per_day=s["flagged"] / 12 / s["days"],
                         share_flagged=s["flagged"] / (s["days"] * 288 * 200), incidents=s["incidents"], detected=s["detected"],
                         episodes_per_day=n_ep / s["days"], episode_precision=np.average(g["episode_precision"].fillna(0), weights=g["episodes_per_day"] * g["days"]) if n_ep else np.nan,
                         threshold=np.nan))
    t = pd.concat([t, pd.DataFrame(pool)], ignore_index=True)
    t.to_csv(TABLES_DIR / "coverage_tiers.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    show = t.assign(precision=(100 * t["precision"]).round(2), recall=(100 * t["recall"]).round(1), share_flagged=(100 * t["share_flagged"]).round(2),
                    km_h_per_day=t["km_h_per_day"].round(1), episodes_per_day=t["episodes_per_day"].round(1), episode_precision=(100 * t["episode_precision"]).round(1),
                    threshold=t["threshold"].round(3))
    print(show.drop(columns=["days", "flagged", "tp", "positives"]).to_string(index=False))
    fig5(data["retrained monthly"])


def fig5(d):
    """Precision and recall against the share of corridor-time flagged (ranked within FIG_RULE), one line per test month."""
    BLUE, ORANGE, MUTED, INK = PALETTE["blue"], PALETTE["orange"], PALETTE["muted"], PALETTE["ink"]
    d = d.copy(); d["day"] = d["dat"].dt.normalize(); by = {"day": "day", "month": "ym"}[FIG_RULE]
    d["r"] = d.groupby(by)["p"].rank(ascending=False, method="first") / d.groupby(by)["p"].transform("size")   # share of the period at or above
    grid = np.geomspace(0.001, 0.3, 60)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, m in enumerate(YMS):
        g = d[d["ym"] == m]; y = g["ACCIDENT"].to_numpy() == 1; r = g["r"].to_numpy(); order = np.argsort(r); rs, ys = r[order], y[order]
        cum = np.cumsum(ys); k = np.searchsorted(rs, grid, side="right"); tp = cum[np.maximum(k - 1, 0)]
        prec, rec = tp / np.maximum(k, 1), tp / y.sum()
        ax.plot(100 * grid, prec, color=BLUE, lw=1.0, alpha=0.9); ax.plot(100 * grid, rec, color=ORANGE, lw=1.0, alpha=0.9)
        if i == 0:
            ends = (prec[-1], rec[-1])
    ax.annotate("precision", (30, ends[0]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center", annotation_clip=False)
    ax.annotate("recall", (30, ends[1]), xytext=(4, -6), textcoords="offset points", fontsize=8, color=INK, va="center", annotation_clip=False)
    base = float(d["ACCIDENT"].mean())
    ax.axhline(base, color=MUTED, lw=1.0, ls=":"); ax.annotate("base rate", (0.1, base), xytext=(2, -10), textcoords="offset points", fontsize=7, color=MUTED)
    for c in COV:
        ax.axvline(100 * c, color=MUTED, ls="--", lw=1.0)
        ax.annotate(f"{100 * c:g} % = {c * 200 * 24:,.0f} km·h a day", (100 * c, 0.03), xytext=(-3, 0), xycoords=("data", "axes fraction"),
                    textcoords="offset points", fontsize=7.5, color=INK, rotation=90, ha="right", va="bottom",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.1, 30); ax.set_ylim(0.5 * base, 1.0)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.set_xlabel(f"Coverage: share of {'each day' if FIG_RULE == 'day' else 'the month'}'s segment-intervals flagged (log scale)"); ax.set_ylabel("Precision / recall (log scale)")
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig5_coverage_tiers.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("written", FIGURES_DIR / "fig5_coverage_tiers.pdf")


if __name__ == "__main__":
    main()
