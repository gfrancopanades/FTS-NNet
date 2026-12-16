#!/usr/bin/env python3
"""Fig. 3: precision-recall curves of the benchmark, pooled over the five test months (May-September 2025).

Panels follow Table 2: (i) Stage-1 forecaster swap, (ii) Stage-2 classifier swap, (iii) the other configurations of
Table 2(c)-(d) (no decomposition, other complete systems, real-time references). Scores and arm definitions come from
paper_tables.py (Book, S1, S2), so the curves and Table 2 read the same files. Each panel has its own legend: the proposed
system in ink and at most six other arms in the fixed categorical order; the remaining arms are thin grey lines.
Legend values are the five-month mean AUPRC of Table 2.
usage: python fig3_pr_curves.py      (after paper_tables.py; about 30 GB of memory)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import FIGURES_DIR  # noqa: E402
from src.evaluation.plot_style import PALETTE, apply  # noqa: E402
import paper_tables as fp  # noqa: E402

apply()
OUT = FIGURES_DIR
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]          # validated categorical order (plot_style.py)
INK, GREY = "#1a1a19", "#c9c8c1"
T2 = pd.read_csv(fp.OUT / "table2_benchmark.csv").drop_duplicates("arm").set_index("arm")


def clean(n):
    return n.replace("$\\geq$", "≥").replace(" (real-time reference)", ", real time").replace(" (real-time ref.)", ", real time")


def curve(B, k):
    y = np.concatenate([B.base[m]["ACCIDENT"].to_numpy() for m in fp.YMS]); p = B.get(k, fp.YMS)
    pr, rc, _ = precision_recall_curve(y, p); k = rc > 0; pr, rc = pr[k], rc[k]   # curve starts at the first positive: recall-0 points (precision 0 or 1) are not drawn on a log axis
    i = np.unique(np.r_[np.linspace(0, len(rc) - 1, 3000).astype(int), len(rc) - 1])
    return rc[i], pr[i], float(y.mean())


def panel(ax, B, title, items, proposed, n_col=6):
    have = [(k, clean(n)) for k, n in items if B.have(k, fp.YMS) and k in T2.index]
    have.sort(key=lambda q: -T2.loc[q[0], "five_auprc"])
    shown = [q for q in have if q[0] != proposed][:n_col]; rest = [q for q in have if q[0] != proposed and q not in shown]
    base = None
    for k, _ in rest:
        r, p, base = curve(B, k); ax.plot(r, p, color=GREY, lw=0.6, zorder=1)
    if rest:
        ax.plot([], [], color=GREY, lw=0.8, label=f"{len(rest)} other configurations")
    for c, (k, n) in zip(CAT, shown):
        r, p, base = curve(B, k); ax.plot(r, p, color=c, lw=1.2, zorder=2, label=f"{n} ({T2.loc[k, 'five_auprc']:.4f})")
    r, p, base = curve(B, proposed)
    ax.plot(r, p, color=INK, lw=2.0, zorder=3, label=f"Proposed: GNN-GRU + MLP + focal ({T2.loc[proposed, 'five_auprc']:.4f})")
    ax.axhline(base, color=PALETTE["muted"], ls=":", lw=1.0)
    ax.set_yscale("log"); ax.set_ylim(base * 0.5, 1.0); ax.set_xlim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.set_title(title, loc="left", fontsize=9); ax.set_xlabel("Recall of crash-affected states")
    h, lab = ax.get_legend_handles_labels(); order = [len(lab) - 1] + list(range(len(lab) - 1))
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=7.5, ncol=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True); B = fp.Book(); P = f"stage1>mlp:{fp.PROP}"
    a = [("stage1>mlp:" + k, n) for k, n in fp.S1]
    b = [("clf:" + k, n) for k, n in fp.S2 if k != "mlp_focal"] + [("C10", "BL-C10 Historical risk (EB hotspot)")]
    c = [("E7", "BL-E7 MLP-Focal on past traffic ($\\geq$72 h)"), ("E8", "BL-E8 GBDT on past traffic ($\\geq$72 h)"), ("E10", "BL-E10 Direct MLP-Focal, covariates only"),
         ("E5", "BL-E5 Transformer e2e, covariates only"), ("E11", "BL-E11 MLP-Focal on measured traffic (real-time reference)"),
         ("E1", "BL-E1 MSGNN e2e, measured traffic (real-time reference)"), ("E9", "BL-E9 Direct GBDT, covariates only"), ("E4", "BL-E4 LSTM e2e, covariates only"),
         ("E6", "BL-E6 LSTM e2e, past traffic ($\\geq$72 h)"), ("E0", "BL-E0 Transformer e2e, measured traffic (real-time reference)"),
         ("E3", "BL-E3 LSTM e2e, measured traffic (real-time reference)"), ("E12", "BL-E12 Transformer e2e, past traffic ($\\geq$72 h)"),
         ("E13", "BL-E13 GNN-GRU forecast + Transformer")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), sharey=True)
    for ax, (t, items) in zip(axes, (("(i) Stage-1 forecaster swap", a), ("(ii) Stage-2 classifier swap", b),
                                    ("(iii) Other configurations and real-time references", c))):
        panel(ax, B, t, items, P)
    axes[0].set_ylabel("Precision (log scale)")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig3_pr_curves.{ext}", dpi=400, bbox_inches="tight", facecolor="white")
    print("written", OUT / "fig3_pr_curves.pdf")


if __name__ == "__main__":
    main()
