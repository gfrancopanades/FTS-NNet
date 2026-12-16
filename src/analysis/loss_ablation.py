#!/usr/bin/env python3
"""Focal-loss ablation of the proposed classifier (GNN-GRU -> MLP, BL-C5), five rolling-origin months.

Table S11. The classifier is refitted on the training rows, so it needs the Stage-1 forecast of those rows: it reads the
second fit of the proposed forecaster (settings.REFIT, same configuration and seed 3), whose own focal-loss run
(stage2/REFIT/mlp_focal) is the reference row. For each test month the MLP is retrained as in that run (same Stage-1
forecast, data matrices, architecture, optimiser, five training blocks and the setting that month selected, 'paper_tuned'
or 'default'); only the loss changes.
The focal loss is  a_t (1 - p_t)^gamma BCE  (src/models/benchmark_classifiers.py _FocalLoss), so
  bce           alpha 0.5,      gamma 0         plain cross-entropy (scaled by 0.5)
  weighted_bce  alpha 1 - pi,   gamma 0         class-weighted cross-entropy (pi = positive share of the training rows),
                                                the usual imbalance remedy (as in BL-C4 and BL-C6)
  alpha_only    alpha selected, gamma 0         the focal class weight without the modulating term
  gamma_only    alpha 0.5,      gamma selected  the modulating term without the class weight
  focal         alpha selected, gamma selected   the focal loss itself, rerun on the same forecast (the reference cell)
Writes <run root>/benchmark/stage2_ablation/<REFIT>/mlp_<variant>/fold_<ym>/{test.parquet,done.json}.
usage: python loss_ablation.py --test-ym 202506 [--variants focal bce weighted_bce alpha_only gamma_only]   (PYTHONHASHSEED=0, ~120 GB)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import REFIT  # noqa: E402
import stage2_views as fx  # noqa: E402

S1, TOKEN = REFIT, "mlp_focal"
VARIANTS = ("focal", "bce", "weighted_bce", "alpha_only", "gamma_only")


def loss_params(variant, sel, pi):
    return {"focal": (sel["alpha"], sel["gamma"]), "bce": (0.5, 0.0), "weighted_bce": (1.0 - pi, 0.0), "alpha_only": (sel["alpha"], 0.0),
            "gamma_only": (0.5, sel["gamma"])}[variant]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test-ym", type=int, required=True)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=VARIANTS); a = ap.parse_args(); ym = a.test_ym
    assert os.environ.get("PYTHONHASHSEED") == "0"
    done = json.load(open(fx.ROOT / "stage2" / S1 / TOKEN / f"fold_{ym}" / "done.json")); sel = done["params"]
    todo = [v for v in a.variants if not (fx.ROOT / "stage2_ablation" / S1 / f"mlp_{v}" / f"fold_{ym}" / "done.json").exists()]
    if not todo:
        print("nothing to do"); return
    data = fx.ROOT / "tmp" / f"ablation_{os.environ.get('SLURM_JOB_ID', 'x')}" / f"{S1}_forecast_{ym}"
    try:
        if not (data / "meta.json").exists():
            fx.prep(ym, S1, "forecast", data)
        pi = float(pd.read_parquet(data / "train_keys.parquet", columns=["ACCIDENT"])["ACCIDENT"].mean())
        print(f"{ym}: proposed setting '{done['selected']}' {sel}; positive share of the training rows {pi:.5f}", flush=True)
        for v in todo:
            al, ga = loss_params(v, sel, pi); kw = dict(sel, alpha=float(al), gamma=float(ga))
            fx.candidates = lambda token, kw=kw: {"fixed": kw}                       # the proposed setting, loss changed only
            out = fx.ROOT / "stage2_ablation" / S1 / f"mlp_{v}" / f"fold_{ym}"
            print(f"--- {v}: alpha {al:.4f} gamma {ga:.3f}", flush=True)
            fx.run(TOKEN, ym, S1, "forecast", data, out, False, False)
            d = json.load(open(out / "done.json")); d.update(variant=v, proposed_setting=done["selected"], train_positive_share=pi)
            json.dump(d, open(out / "done.json", "w"), indent=1, default=str)
    finally:
        shutil.rmtree(data.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
