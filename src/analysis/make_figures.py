#!/usr/bin/env python3
"""Figures 4, 6 and 7 of the paper (proposed system: GNN-GRU gnn_gru_t18 -> MLP + focal loss).

  fig4_risk_map            risk map of the June 2025 day with the most crash-affected intervals, one panel per direction
                           of travel, crash-affected intervals outlined; the colour bar marks the scores that bound the
                           1 % and 10 % coverage tiers of June (the month's top 1 % and 10 %, as in Table 4)
  fig6_reliability         reliability curve of the June 2025 scores (score deciles against observed frequency)
  fig7_grouped_importance  drawn by fig_importance.py
Fig. 1 is drawn by fig1_horizon_resolution.py, Fig. 3 by fig3_pr_curves.py and Fig. 5 by coverage_tiers.py; Fig. 2 is a diagram.
The shared style (src/evaluation/plot_style.py: palette validated for colour-vision deficiency) is applied.
usage: python make_figures.py      (after paper_tables.py; about 3 GB of memory)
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
from settings import BENCH, FIGURES_DIR  # noqa: E402
from src.evaluation.plot_style import PALETTE, apply  # noqa: E402

apply()
OUT = FIGURES_DIR
RUN = BENCH
BLUE, ORANGE, AQUA, INK, MUTED, GRID = PALETTE["blue"], PALETTE["orange"], PALETTE["aqua"], PALETTE["ink"], PALETTE["muted"], PALETTE["grid"]
SEG_KM, BIN_H = 1.0, 5.0 / 60.0


def scores(ym):
    return pd.read_parquet(RUN / "stage2" / "gnn_gru_t18" / "mlp_focal" / f"fold_{ym}" / "test.parquet")


def tiers(p):
    """Scores at the boundary of the month's top 1 % and top 10 % (the narrow and wide coverage tiers)."""
    s = np.sort(p)[::-1]; return float(s[int(np.ceil(0.01 * len(s))) - 1]), float(s[int(np.ceil(0.10 * len(s))) - 1])


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("written", OUT / f"{name}.pdf")


def fig4(df, t_hi, t_adv):
    day = str(df[df["ACCIDENT"] == 1]["dat"].dt.date.value_counts().idxmax())             # most crash-affected intervals
    d = df[(df["dat"] >= day) & (df["dat"] < pd.Timestamp(day) + pd.Timedelta("1D"))]
    vmax = max(t_hi, float(d["p"].quantile(0.999)))
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    for ax, (sen, name) in zip(axes, ((1, "north–south (kilometre posts increasing)"), (0, "south–north (kilometre posts decreasing)"))):   # coding of Section 3.1
        ds = d[d["sen"] == sen]
        piv = ds.pivot_table(index="pk", columns=ds["dat"].dt.hour + ds["dat"].dt.minute / 60, values="p", aggfunc="max")
        im = ax.pcolormesh(piv.columns, piv.index, piv.to_numpy(), cmap="magma_r", vmin=0, vmax=vmax, shading="auto", rasterized=True)
        cr = ds[ds["ACCIDENT"] == 1].copy(); cr["h"] = cr["dat"].dt.hour + cr["dat"].dt.minute / 60
        for _, g in cr.groupby("incident_id"):                                                  # outline of each incident's logged extent
            ax.add_patch(plt.Rectangle((g["h"].min(), g["pk"].min() - 0.5), g["h"].max() - g["h"].min() + 5 / 60, g["pk"].max() - g["pk"].min() + 1,
                                       fill=False, edgecolor=AQUA, lw=1.4, zorder=3))
        n_inc = cr["incident_id"].nunique()
        ax.plot([], [], "s", mfc="none", mec=AQUA, mew=1.4, label=f"crash-affected intervals of {n_inc} incident{'s' if n_inc > 1 else ''} ({len(cr)} intervals)")
        ax.set_ylabel("Kilometre post"); ax.set_title(f"Direction of travel: {name}", loc="left", fontsize=9)
        if len(cr):
            ax.legend(loc="upper left", fontsize=8)
        else:
            ax.text(0.01, 0.95, "no crash-affected interval logged", transform=ax.transAxes, fontsize=8, va="top")
    axes[-1].set_xlabel("Hour of day"); axes[-1].set_xticks(range(0, 25, 3))
    cb = fig.colorbar(im, ax=axes, pad=0.02, fraction=0.04)
    cb.set_label("Score of a crash-affected state (ranking, not a probability)", fontsize=8)
    cb.ax.axhline(t_hi, color=BLUE, lw=2); cb.ax.axhline(t_adv, color=ORANGE, lw=2)
    marks = {t_hi: f"{t_hi:.2f}: 1 % coverage", t_adv: f"{t_adv:.2f}: 10 % coverage"}       # tier boundaries as labelled ticks
    ticks = {t: f"{t:.1f}" for t in np.arange(0, vmax, 0.1) if all(abs(t - m) > 0.05 * vmax for m in marks)} | marks
    cb.set_ticks(sorted(ticks)); cb.set_ticklabels([ticks[t] for t in sorted(ticks)]); cb.ax.tick_params(labelsize=7)
    save(fig, "fig4_risk_map")
    print(f"  {day}: {len(d):,} intervals, {int(d['ACCIDENT'].sum())} crash-affected, {int((d['p'] >= t_hi).sum())} in the 1 % tier")


def fig6(y, p):
    q = pd.qcut(p, 10, duplicates="drop"); g = pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).agg(p=("p", "mean"), y=("y", "mean"))
    g = g[g["y"] > 0]; base = float(y.mean())
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    pad = 0.15 * (g["p"].max() - g["p"].min()); x = np.linspace(max(g["p"].min() - pad, 1e-6), g["p"].max() + pad, 50)
    ax.plot(x, x, color=MUTED, lw=1.0, ls="--", label="perfect calibration")
    ax.plot(g["p"], g["y"], "-o", color=BLUE, lw=1.8, ms=5, label="proposed map (score deciles)")
    ax.axhline(base, color=MUTED, lw=1.0, ls=":", label=f"base rate ({100 * base:.2f} %)")
    ax.set_yscale("log"); ax.set_xlim(x[0], x[-1]); ax.set_ylim(0.5 * g["y"].min(), 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.set_xlabel("Mean score of the bin")
    ax.set_ylabel("Observed frequency of crash-affected\nstates (log scale)")
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(0, 0.68))
    save(fig, "fig6_reliability")
    print(f"  mean score {p.mean():.3f} against a base rate of {base:.5f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jun = scores(202506); y, p = jun["ACCIDENT"].to_numpy(), jun["p"].to_numpy(float)
    t_hi, t_adv = tiers(p)
    fig4(jun, t_hi, t_adv); fig6(y, p)


if __name__ == "__main__":
    main()
