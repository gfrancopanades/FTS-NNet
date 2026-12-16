#!/usr/bin/env python3
"""The five crash-rate inputs of Stage 2 on the cache grid of one test month, for the end-to-end networks (end2end.py).

Same code path as stage2.prep up to ap7_data.add_oof_eb_priors, so every cell receives exactly the value its Stage-2
row receives: training rows estimated from the other four training blocks, test rows from the whole training period.
Rows are in the order of cache/<M>/keys.parquet (checked).

  usage: end2end_crash_rates.py --test-ym M   ->  <run root>/benchmark/e2e_inputs/eb_<M>.npy (rows x 5, float32) and eb_<M>.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import stage1 as f

EB = ["eb_sen_pk", "eb_sen_pk_kern", "eb_sen_pk_hb_dt", "eb_sen_pk_hor_dt", "eb_sen_pk_hb_rain"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test-ym", type=int, required=True); ym = ap.parse_args().test_ym
    from ap7_features import Timer, add_oof_eb_priors, attach_incident_metadata, build_v2_targets_and_features, load_fold_dataset_v2
    assert os.environ.get("PYTHONHASHSEED") == "0"
    timer = Timer(); out = f.OUT / "e2e_inputs"; out.mkdir(exist_ok=True)
    df, _, test_end = load_fold_dataset_v2(ym, timer)
    df, _ = build_v2_targets_and_features(df, timer)
    df, _ = attach_incident_metadata(df, test_end, timer)
    df = add_oof_eb_priors(df, timer, target_col="ACCIDENT")
    k = pd.read_parquet(f.OUT / "cache" / str(ym) / "keys.parquet", columns=["dat", "sen", "pk", "block_id", "t_ix", "s_ix", "p_ix"])
    for c in ("dat", "sen", "pk", "block_id"):
        assert np.array_equal(df[c].to_numpy(), k[c].to_numpy()), c
    e = df[EB].to_numpy(np.float32); assert np.isfinite(e).all()
    acc = np.load(f.OUT / "cache" / str(ym) / "acc.npy", mmap_mode="r")
    a = np.asarray(acc[k["t_ix"].to_numpy(), k["s_ix"].to_numpy(), k["p_ix"].to_numpy()]) > 0
    agree = float((a == (df["ACCIDENT"].to_numpy() > 0)).mean())     # the networks' label against the label the rates are built from
    np.save(out / f"eb_{ym}.npy", e)
    tr, te = k["block_id"].to_numpy() >= 0, k["block_id"].to_numpy() < 0
    info = dict(test_ym=ym, rows=len(e), label_agreement=agree, columns=EB,
                quantiles={c: {s: [float(q) for q in np.quantile(e[m, i], [0, .01, .5, .99, 1])] for s, m in (("train", tr), ("test", te))} for i, c in enumerate(EB)})
    json.dump(info, open(out / f"eb_{ym}.json", "w"), indent=1)
    timer.log(f"EB {ym}: {len(e):,} rows, label agreement with acc.npy {agree:.6f}; medians " + ", ".join(f"{c} {np.median(e[:, i]):.2e}" for i, c in enumerate(EB)))


if __name__ == "__main__":
    main()
