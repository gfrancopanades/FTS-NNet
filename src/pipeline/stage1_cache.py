#!/usr/bin/env python3
"""Write one month's network inputs to disk once, so every network run on that
month reads identical arrays and needs no data loading of its own.

cache/<ym>/X.npy  (T,2,P,C) float32 raw inputs     Y.npy (T,2,P,16) targets   M.npy valid-target mask
          acc.npy (T,2,P)   crash label            t.npz  block, day limits, timestamps, column names
          keys.parquet      dat, sen, pk, block_id + grid indices of every row, in Stage-2 row order"""
import argparse
import json
import os

import numpy as np

import stage1 as f

ap = argparse.ArgumentParser(); ap.add_argument("--test-ym", type=int, required=True); a = ap.parse_args()
out = f.OUT / "cache" / str(a.test_ym); out.mkdir(parents=True, exist_ok=True)
timer = f.Timer()
df, _, _ = f.load_fold_dataset_v2(a.test_ym, timer)
df, gi = f.build_v2_targets_and_features(df, timer)
g = f.Grids(df, gi)
dt = np.diff(gi["unique_t"]).astype("timedelta64[m]").astype(int)
print("time steps other than 5 min:", int((dt != 5).sum()), flush=True)
np.save(out / "X.npy", g.X); np.save(out / "Y.npy", g.Y); np.save(out / "M.npy", g.M.astype(np.uint8))
acc = np.zeros((g.T, 2, g.P), np.uint8); acc[g.ix] = df["ACCIDENT"].to_numpy(np.uint8); np.save(out / "acc.npy", acc)
np.savez(out / "t.npz", blk=g.blk, lo=g.lo, hi=g.hi, unique_t=gi["unique_t"].astype("datetime64[s]").astype(np.int64),
         static_idx=np.array(g.static_idx), cols=np.array(g.cols))
k = df[["dat", "sen", "pk", "block_id", "ACCIDENT"]].copy()
k["t_ix"], k["s_ix"], k["p_ix"] = (np.asarray(v, np.int32) for v in g.ix)
k.to_parquet(out / "keys.parquet", index=False)
json.dump(dict(T=g.T, P=g.P, C=len(g.cols)), open(out / "done.json", "w"))
timer.log(f"CACHE {a.test_ym}: X {g.X.shape} {g.X.nbytes / 2**30:.1f} GiB")
