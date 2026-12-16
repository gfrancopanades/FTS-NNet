#!/usr/bin/env python3
"""Table S12. Crash rates of the training rows estimated strictly from earlier months: does the classifier change?

The five Stage-2 crash-rate features (EB-shrunk rates per direction x post, smoothed over posts, per post x hour band x
day type, per post x hour x day type, per post x hour band x rain) are, in the benchmark, estimated
  - for the test month: from all training rows, i.e. strictly before the test month;
  - for a training row of block b: from the other four training blocks, earlier AND later ones (block out-of-fold).
Here every row instead gets the rates of its cell estimated from the rows strictly before its calendar month, the same
definition for training, validation and test rows. The test-month features are therefore unchanged; only the training
rows differ. Rows of the first training month have no history (left missing, filled with the training mean as any other
missing input).

Everything else is the run of the proposed classifier on the second fit of the proposed forecaster (settings.REFIT: the
classifier is refitted, so it needs the forecast of the training rows): same forecast, rows, blocks, candidates
('paper_tuned' and 'default', chosen on block 4) and five-block test mean. Compare with stage2/REFIT/mlp_focal
(block out-of-fold rates).
Writes <run root>/benchmark/stage2_pastonly/<REFIT>/mlp_focal/fold_<ym>/{test.parquet,done.json}.
usage: python pastonly_crash_rates.py --test-ym 202506   (PYTHONHASHSEED=0, ~120 GB)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import REFIT  # noqa: E402
import stage2_views as fx  # noqa: E402
import ap7_features  # noqa: E402
from ap7_data import compute_eb_priors_from_slice  # noqa: E402

S1, TOKEN = REFIT, "mlp_focal"
COLS = ["eb_sen_pk", "eb_sen_pk_kern", "eb_sen_pk_hb_dt", "eb_sen_pk_hor_dt", "eb_sen_pk_hb_rain"]


def past_only_eb_priors(df, timer, target_col="ACCIDENT", prefix=""):
    """Same five EB rates as ap7_data.add_oof_eb_priors, each row's from the rows strictly before its calendar month."""
    need = ["sen", "pk", "hor", "hor_band", "daytype", "is_raining", target_col]
    ym = df["ym"].to_numpy()
    for c in COLS:
        df[prefix + c] = np.full(len(df), np.nan, np.float32)
    months = np.unique(ym)
    for m in months[1:]:
        fit, tgt = ym < m, ym == m
        res = compute_eb_priors_from_slice(df.loc[fit, need], df.loc[tgt, need], target_col)
        for c in COLS:
            df.loc[tgt, prefix + c] = np.asarray(res[c], np.float32)
    te = df["block_id"].to_numpy() < 0
    assert (ym[te] == months[-1]).all() and (ym[~te] < months[-1]).all(), "the test month must be the last month"
    timer.log(f"past-only crash rates: {len(months)} months, first month {months[0]} without history")
    return df


ap7_features.add_oof_eb_priors = past_only_eb_priors          # fx.prep imports it from ap7_features at call time


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test-ym", type=int, required=True); ym = ap.parse_args().test_ym
    assert os.environ.get("PYTHONHASHSEED") == "0"
    out = fx.ROOT / "stage2_pastonly" / S1 / TOKEN / f"fold_{ym}"
    if (out / "done.json").exists():
        print("nothing to do"); return
    data = fx.ROOT / "tmp" / f"pastonly_{os.environ.get('SLURM_JOB_ID', 'x')}" / f"{S1}_forecast_{ym}"
    try:
        fx.prep(ym, S1, "forecast", data)
        fx.run(TOKEN, ym, S1, "forecast", data, out, False, False)
        ref = json.load(open(fx.ROOT / "stage2" / S1 / TOKEN / f"fold_{ym}" / "done.json"))
        d = json.load(open(out / "done.json")); d.update(crash_rates="past-only", reference_out_of_fold=dict(auprc=ref["auprc"], selected=ref["selected"]))
        json.dump(d, open(out / "done.json", "w"), indent=1, default=str)
        print(f"{ym}: past-only AUPRC {d['auprc']:.5f} ({d['selected']}) against out-of-fold {ref['auprc']:.5f} ({ref['selected']})", flush=True)
    finally:
        shutil.rmtree(data.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
