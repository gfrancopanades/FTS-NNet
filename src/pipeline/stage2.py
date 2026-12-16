#!/usr/bin/env python3
"""Stage 2: the classifiers of Table 2(b), all under one set of conditions.

Every classifier reads the same Stage-1 forecast (the proposed GNN-GRU, gnn_gru_t18, by default), the same
150 features, the same training rows (all positives + a fixed 15 % of the negatives) and the same 5
chronological blocks; the test score is the mean of the 5 block models.

The classes are in src/models. Each classifier gets two candidates, its tuned setting (Table D.3a,
experiments/stage2_tuned_hyperparameters.csv) and its library defaults, fitted on blocks 0-3 and compared
by block-4 AUPRC. Only training data decides; no selection step sees the test month.
The proposed Stage 2 is mlp_focal (BL-C5, MLP + focal loss).

  --prep --test-ym M [--s1 FORECAST]      build the matrices of month M once
  --clf NAME --test-ym M [--s1 FORECAST]  fit and score one classifier
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
from settings import BENCH, REPO, STAGE2_TUNED  # noqa: E402

FTS_ROOT = str(REPO)
TUNED = STAGE2_TUNED
CLFS = {  # token -> (paper id, row of Table D.3a)
    "logreg": ("BL-C0", "C2_C0_LogReg"), "random_forest": ("BL-C1", "C2_C1_RF"), "xgb_smote": ("BL-C2", "C2_C2_SMOTE"),
    "balanced_bagging_xgb": ("BL-C3", "C2_C3_Bagging"), "two_stage_mlp": ("BL-C4", "C2_C4_MLP2stage"),
    "mlp_focal": ("BL-C5", "C2_C5_Focal"), "gbdt_one_stage": ("BL-C6", "C2_C6_GBDT1"),
    "gbdt_two_stage": ("BL-C7", "C2_C7_GBDT2"), "mlp_focal_two_stage": ("BL-C8", "C2_C8_MLPF2"),
    "gbdt_mlp_supervisor": ("BL-C9", "C2_C9_GBDTMLP"), "mlp_gated": ("BL-C12", "C2_C12_MLPGate"),
    "gbdt_prox": ("BL-T1", "C2_T1_GBDTProx"), "gbdt_focal": ("BL-T5", "C2_T5_GBDTFocal")}
KEYS = ["dat", "ym", "day_int", "sen", "pk", "ACCIDENT", "incident_id"]


def prep(ym, s1, root):
    from ap7_features import Timer, add_oof_eb_priors, attach_incident_metadata, build_v2_targets_and_features, load_fold_dataset_v2
    from stage1 import S2_NAME, SAVED
    from stage2_features import (DIRECT_COV_V2_FULL, NEG_SAMPLE_RATE, RNG_SEED, S1_DERIVED_V2, S1_PRED_COLS,
                                      compute_s1_derived_features)
    assert os.environ.get("PYTHONHASHSEED") == "0"
    timer = Timer(); out = root / "stage2_data" / s1 / f"fold_{ym}"; out.mkdir(parents=True, exist_ok=True)
    df, _, test_end = load_fold_dataset_v2(ym, timer)
    df, gi = build_v2_targets_and_features(df, timer)
    df, _ = attach_incident_metadata(df, test_end, timer)
    df = add_oof_eb_priors(df, timer, target_col="ACCIDENT")
    s = pd.read_parquet(SAVED[s1](ym) if s1 in SAVED else root / "stage1" / s1 / f"fold_{ym}" / "s1_all.parquet")   # a refitted forecast
    for k in ("dat", "sen", "pk", "block_id"):
        assert np.array_equal(s[k].to_numpy(), df[k].to_numpy()), k
    df = df.drop(columns=[c for c in S1_PRED_COLS if c in df.columns])
    df = pd.concat([df, s[S1_PRED_COLS].astype(np.float32)], axis=1); del s; gc.collect()
    df = compute_s1_derived_features(df, gi, timer)
    feats = DIRECT_COV_V2_FULL + S1_DERIVED_V2
    te = df["is_test"].to_numpy() == 1
    # fixed negative subsample: the seed is derived from the name S2_NAME (needs PYTHONHASHSEED=0)
    keep = np.random.default_rng(RNG_SEED + abs(hash(S2_NAME)) % 10000).random(len(df)) < NEG_SAMPLE_RATE
    tr = ~te & ((df["ACCIDENT"].to_numpy() > 0) | keep)
    ix = np.flatnonzero(tr)
    ix = ix[np.argsort(df["dat"].to_numpy()[ix], kind="stable")]          # time order: the classes hold out the last part
    np.save(out / "X_train.npy", df[feats].iloc[ix].to_numpy(np.float32))
    np.save(out / "X_test.npy", df.loc[te, feats].to_numpy(np.float32))
    df.iloc[ix][["dat", "day_int", "pk", "block_id", "ACCIDENT"]].reset_index(drop=True).to_parquet(out / "train_keys.parquet")
    df.loc[te, KEYS].reset_index(drop=True).to_parquet(out / "test_keys.parquet")
    json.dump(dict(features=feats, neg_rate=NEG_SAMPLE_RATE, n_train=len(ix), n_pos=int(df["ACCIDENT"].to_numpy()[ix].sum())),
              open(out / "meta.json", "w"))
    timer.log(f"PREP {s1} {ym}: {len(ix):,} training rows, {len(feats)} features")


def blocks_by_name(features):
    """The gated MLP's feature blocks, for this pipeline's feature names."""
    import re
    pats = [("site", r"^eb_"), ("traffic", r"^(log_)?hat_|^hist_"),
            ("weather", r"3d_fcst|rain|wet|wind|visib|precip|temp|cold|sun|dark|twilight"),
            ("geometry", r"curv|pend|^geo_|elev|junc|weave|drop|car|lane|segment|loc_id|^pk$|^sen$|v_ff|cap_static|radius|^up5|slope|maxspeed"),
            ("calendar", r".")]
    b = {}
    for i, f in enumerate(features):
        b.setdefault(next(n for n, p in pats if re.search(p, f)), []).append(i)
    return b


def patch_paper_classes(keys):
    """Give the classes of src/models the day and instant of each row through the index."""
    from src.models import benchmark_classifiers as bc, benchmark_classifiers_mlp_family as mf, benchmark_classifiers_tree_family as tf
    day = keys["day_int"].to_numpy(np.int64)
    ts = keys["dat"].to_numpy().astype("datetime64[m]").astype(np.int64)
    bc.day_index = mf.day_index = lambda X: day[np.asarray(X.index)]
    mf._timestamp_key = tf._timestamp_key = lambda X: pd.Series(ts[np.asarray(X.index)], index=X.index)
    mf.split_blocks = blocks_by_name

    class OneSplit:           # one candidate is fitted at a time, so the classes' inner grid search has nothing to choose
        def __init__(self, **k): pass
        def split(self, X): n = len(X); yield np.arange(0, n, 25), np.arange(12, n, 25)
    bc.TimeSeriesSplit = OneSplit
    # Logistic regression is a convex problem: the exact Newton solver reaches the same optimum as the classes' own solvers
    # (logreg_solver_check.py: same validation AUPRC to 1e-5) in seconds instead of hours.
    from sklearn.linear_model import LogisticRegression
    class Exact(LogisticRegression):
        def fit(self, X, y): return super().fit(np.asarray(X, np.float64), y)
    bc.LogisticRegression = lambda **k: Exact(C=k["C"], class_weight=k["class_weight"], solver="newton-cholesky", max_iter=200, tol=1e-6)
    reg = dict(bc.CLASSIFIER_REGISTRY)
    reg["mlp_gated"], reg["gbdt_prox"] = mf.MLPGatedBlocks, tf.GBDTProximity
    return reg


def candidates(token):
    from src.models.classifier_search import _Fixed
    from src.models.classifier_search_spaces import incumbent, suggest
    d = pd.read_csv(TUNED); r = d[d["key"] == CLFS[token][1]].iloc[0]
    tuned = {}
    for c in d.columns:
        if c.startswith("selected.") and pd.notna(r[c]) and str(r[c]) not in ("--", ""):
            v = r[c]
            if not isinstance(v, str) or c != "selected.hidden":
                try: v = float(v); v = int(v) if v.is_integer() and not c.endswith(("alpha", "gamma", "eta", "rate")) else v
                except ValueError: pass
            tuned[c[9:]] = v
    out = {}
    for name, p in (("paper_tuned", tuned), ("default", incumbent(token))):   # paper_tuned = the setting of Table D.3a
        kw = suggest(token, _Fixed(p))
        x = kw.get("xgb_params")
        if x is not None and token != "gbdt_prox":
            x.pop("scale_pos_weight_mult", None)                # only the BL-T classes read it; XGBoost ignores it
        out[name] = kw
    return out


def fit(reg, token, kw, X, y):
    import copy
    return reg[token](**copy.deepcopy(kw)).fit(X, y)


def run(token, ym, s1, root, smoke):
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    d = root / "stage2_data" / s1 / f"fold_{ym}"; meta = json.load(open(d / "meta.json"))
    out = root / "stage2" / s1 / token / f"fold_{ym}"; out.mkdir(parents=True, exist_ok=True)
    k = pd.read_parquet(d / "train_keys.parquet"); kt = pd.read_parquet(d / "test_keys.parquet")
    X, Xt = np.load(d / "X_train.npy"), np.load(d / "X_test.npy")
    y, blk = k["ACCIDENT"].to_numpy(np.int8), k["block_id"].to_numpy()
    if smoke:
        sel = np.flatnonzero((y == 1) | (np.arange(len(y)) % 40 == 0)); X, y, blk = X[sel], y[sel], blk[sel]
        k = k.iloc[sel].reset_index(drop=True)
    reg, t0 = patch_paper_classes(k), time.time()
    cand = candidates(token)
    w = np.where(y == 1, 1.0, 1.0 / meta["neg_rate"])           # undo the negative sampling in the validation score
    frame = lambda A, idx: pd.DataFrame(A, columns=meta["features"], index=idx)

    def one(b, name):
        tr, va = np.flatnonzero(blk != b), np.flatnonzero(blk == b)
        mu = np.nan_to_num(np.nanmean(X[tr], axis=0))           # only the traffic history of the first weeks is missing
        fill = lambda A: np.where(np.isfinite(A), A, mu).astype(np.float32)
        m = fit(reg, token, cand[name], frame(fill(X[tr]), tr), y[tr])
        pv = np.asarray(m.predict_proba(frame(fill(X[va]), va)), float)
        ap = float(average_precision_score(y[va], pv, sample_weight=w[va]))
        print(f"[{time.time() - t0:7.0f}s] {token} {ym} block {b} {name}: validation AUPRC {ap:.5f} AUROC {roc_auc_score(y[va], pv):.4f}", flush=True)
        return ap, lambda: np.asarray(m.predict_proba(frame(fill(Xt), np.zeros(len(Xt), int))), float)
    first = {n: one(4, n) for n in cand}
    best = max(first, key=lambda n: first[n][0])
    val, p = [first[best][0]], first[best][1]() / 5.0
    for b in range(4):
        ap, pred = one(b, best); val.append(ap); p = p + pred() / 5.0
    assert np.isfinite(p).all() and len(p) == len(kt)
    kt["p"] = p.astype(np.float32); kt.to_parquet(out / "test.parquet", index=False)
    yt = kt["ACCIDENT"].to_numpy()
    res = dict(token=token, paper_id=CLFS[token][0], test_ym=ym, stage1=s1, selected=best, params=cand[best],
               validation={n: v[0] for n, v in first.items()}, block_auprc=val,
               auprc=float(average_precision_score(yt, p)), auroc=float(roc_auc_score(yt, p)), seconds=round(time.time() - t0))
    json.dump(res, open(out / "done.json", "w"), indent=1, default=str)
    print(f"DONE {token} {ym} ({best}): AUPRC={res['auprc']:.5f} AUROC={res['auroc']:.4f} [{res['seconds']}s]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-ym", type=int, required=True); ap.add_argument("--clf", choices=list(CLFS))
    ap.add_argument("--s1", default="gnn_gru_t18"); ap.add_argument("--prep", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    ROOT = BENCH
    if a.prep:
        prep(a.test_ym, a.s1, ROOT)
    else:
        if a.smoke and not (ROOT / "smoke" / "stage2_data").exists():
            (ROOT / "smoke").mkdir(exist_ok=True); (ROOT / "smoke" / "stage2_data").symlink_to(ROOT / "stage2_data")
        run(a.clf, a.test_ym, a.s1, ROOT / "smoke" if a.smoke else ROOT, a.smoke)
