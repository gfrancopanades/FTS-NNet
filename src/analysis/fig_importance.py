#!/usr/bin/env python3
"""Fig. 7: AUPRC decrease when each group of Stage-2 variables is permuted jointly (proposed system, June 2025), as a share
of the model's AUPRC. Panel (a): the nine variable groups of Section 4.3; panel (b): combined groups.
Reads tableS10a_permutation_groups.csv (importance_groups.py); writes <figures>/fig7_grouped_importance.{pdf,png}.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import FIGURES_DIR, SUPP_DIR  # noqa: E402

INK, INK2, GRID, AXIS, BAR = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#2a78d6"   # paper palette (src/evaluation/plot_style.py)
NAME = {"forecast: speed level": "Forecast speed level",
        "forecast: speed dispersion and instability": "Forecast speed dispersion\nand instability",
        "forecast: congestion and queue probability": "Forecast congestion and\nqueue probability",
        "forecast: flow, occupancy, heavy vehicles": "Forecast flow, occupancy\nand heavy vehicles",
        "traffic observed >= 72 h before": "Traffic observed ≥ 72 h earlier",
        "crash history (EB crash rates)": "Crash history",
        "road geometry and location": "Road geometry and location",
        "calendar and mobility": "Calendar and mobility",
        "weather and light": "Weather and light",
        "all features derived from the forecast speed (level + dispersion and instability)": "Forecast speed level +\ndispersion and instability",
        "all Stage-1 forecast features": "All Stage-1 forecast variables",
        "all traffic features (forecast + observed >= 72 h before)": "All traffic variables\n(forecast + observed)"}


def main():
    g = pd.read_csv(SUPP_DIR / "tableS10a_permutation_groups.csv")
    g["label"] = [f"{NAME[x]} ({n})" for x, n in zip(g["group"], g["n_features"])]
    fam = g[g["kind"] == "family"].sort_values("drop_share_of_base"); nes = g[g["kind"] == "nested"].sort_values("drop_share_of_base")
    base = (g["drop_auprc"] / g["drop_share_of_base"]).median()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 1, figsize=(3.54, 4.0), sharex=True, gridspec_kw=dict(height_ratios=[len(fam), len(nes)], hspace=0.12))
    for ax, d, tag in zip(axes, (fam, nes), ("(a) variable groups", "(b) combined groups")):
        y = range(len(d)); share = 100 * d["drop_share_of_base"]; sd = 100 * d["drop_sd"] / base
        ax.barh(y, share, height=0.55, color=BAR, zorder=2)
        ax.errorbar(share, y, xerr=sd, fmt="none", ecolor=INK2, elinewidth=0.7, capsize=1.5, zorder=3)
        ax.set_yticks(list(y)); ax.set_yticklabels(d["label"])
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0); ax.axvline(0, color=AXIS, linewidth=0.6, zorder=1)
        ax.set_title(tag, loc="left", fontsize=7, color=INK2, pad=2)
    axes[0].tick_params(axis="x", length=0)
    axes[-1].set_xlabel("AUPRC decrease when the group is permuted\n(% of the model's AUPRC)")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig7_grouped_importance.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    print("written", FIGURES_DIR / "fig7_grouped_importance.pdf")


if __name__ == "__main__":
    main()
