#!/usr/bin/env python3
"""BL-C10, the empirical-Bayes hotspot baseline: each test row is scored by its historical crash rate.

The score is the EB crash rate of the row's directional kilometre, hour of the day and day type (Monday-Thursday, Friday,
Saturday, Sunday), shrunk towards the rate of its 3-hour band (eb_sen_pk_hor_dt of ap7_data.add_oof_eb_priors) and
estimated from the training period before the test month only.
It is one of the five crash-rate features every Stage-2 classifier also reads.

  usage: hotspot.py --test-ym M   ->  <run root>/base_runs/hotspot/fold_M/{test.parquet, done.json}
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ap7_features import Timer, add_oof_eb_priors, attach_incident_metadata, build_v2_targets_and_features, load_fold_dataset_v2
from settings import BASE

KEYS = ["dat", "ym", "day_int", "sen", "pk", "ACCIDENT", "incident_id"]   # the test rows of every arm, in the same order


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--test-ym", type=int, required=True); ym = ap.parse_args().test_ym
    timer = Timer(); out = BASE / "hotspot" / f"fold_{ym}"; out.mkdir(parents=True, exist_ok=True)
    df, _, test_end = load_fold_dataset_v2(ym, timer)
    df, _ = build_v2_targets_and_features(df, timer)
    df, _ = attach_incident_metadata(df, test_end, timer)
    df = add_oof_eb_priors(df, timer, target_col="ACCIDENT")
    te = df["is_test"].to_numpy() == 1
    t = df.loc[te, KEYS].reset_index(drop=True)
    t["p"] = df.loc[te, "eb_sen_pk_hor_dt"].to_numpy(np.float32)
    t.to_parquet(out / "test.parquet", index=False)
    y = t["ACCIDENT"].to_numpy()
    res = dict(arm="BL-C10", score="eb_sen_pk_hor_dt", test_ym=ym, auprc=float(average_precision_score(y, t["p"])), auroc=float(roc_auc_score(y, t["p"])))
    json.dump(res, open(out / "done.json", "w"), indent=1)
    timer.log(f"DONE BL-C10 {ym}: AUPRC={res['auprc']:.5f} AUROC={res['auroc']:.4f}")


if __name__ == "__main__":
    main()
