#!/usr/bin/env python3
"""The rest of the benchmark (Table 2(b)-(d), Table B.4), under the conditions of stage2.py.

Same rows, blocks, candidate selection and scoring as stage2.py. Adds
  - the classifiers not run there: BL-C11, C13, C14, C15, C16, T1 (rerun), T2, T3, T4;
  - other Stage-1 forecasts (--s1 NAME reads stage1/NAME/fold_M/s1_all.parquet; for *_2m its block ids, so Stage 2 is
    also trained on the two months only);
  - the arms without Stage 1 (--view):
      direct_hist    covariates + the >=72-h traffic history, no forecast          (BL-E7, BL-E8)
      direct_nohist  covariates only                                              (BL-E10, BL-E9)
      observed       true values of the 16 quantities in place of their forecasts (BL-E11, real-time reference)
      union          forecast, observed value and their difference                (Section 5.2)
      lagH           covariates + the 16 quantities observed H hours earlier      (lead-time sweep, Table B.4)
      rawlabel       the forecast view trained on the raw stamps instead of the +-15-min label (Table S5b)

Three classes of src/models read column names or row neighbours that differ here. They get the same
operation on this pipeline's columns:
  BL-C13  values at the next kilometre up and down the same carriageway, taken from the full forecast grid
          (the training sample does not contain every neighbour);
  BL-C14, BL-T1  a crash run = consecutive 5-min steps at one kilometre and direction. The class's own code only
          broke runs where the kilometre changed (the submitted version's code), so every crash ever logged at a kilometre was one run;
  BL-T2   baselines per kilometre, direction and hour of the week;  BL-T3  the signs of MONOTONE_MAP_V2."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import stage2 as f2

EXTRA = {"logreg_pk_effects": ("BL-C11", "C2_C11_LogRegPK"), "mlp_ctx": ("BL-C13", "C2_C13_MLPCtx"), "mlp_prox": ("BL-C14", "C2_C14_MLPProx"),
         "mlp_devres": ("BL-C15", "C2_C15_MLPDevRes"), "gbdt_cascade": ("BL-C16", "C2_C6_GBDT1"), "gbdt_resid": ("BL-T2", "C2_T2_GBDTResid"),
         "gbdt_mono": ("BL-T3", "C2_T3_GBDTMono"), "gbdt_block": ("BL-T4", "C2_T4_GBDTBlock")}
CLFS = {**f2.CLFS, **EXTRA}
NB = ["hat_speed", "hat_vol", "hat_speed_std4", "hat_p_decel"]      # speed, flow, speed variability, sudden braking
ROOT = f2.BENCH


def s1_path(s1, ym):
    from stage1 import SAVED
    return SAVED[s1](ym) if s1 in SAVED else ROOT / "stage1" / s1 / f"fold_{ym}" / "s1_all.parquet"


def raw_label(df, test_end, timer):
    """Label check (Table S5b): the label WITHOUT the +-15-min widening, 1 only on the logged stamps themselves.
    Everything downstream (priors, incidents, training rows, test labels) then reads this label."""
    from ap7_data import TRAIN_START, load_raw_stamps
    st = load_raw_stamps(TRAIN_START, str(test_end))
    t5 = lambda d: pd.to_datetime(d).to_numpy("datetime64[ns]").astype(np.int64) // 300_000_000_000
    key = lambda t, s, q: (t * 2 + np.asarray(s, np.int64)) * 1000 + np.asarray(q, np.int64)
    raw = np.isin(key(t5(df["dat"]), df["sen"], df["pk"]), key(t5(st["dat"]), st["sen"], st["pk"]))
    old = df["ACCIDENT"].to_numpy() > 0
    assert old[raw].all(), "a stamp outside the widened label"
    te = df["is_test"].to_numpy() == 1
    timer.log(f"RAW LABEL: {int(raw.sum()):,} stamped cells (test {int(raw[te].sum()):,}) replace {int(old.sum()):,} widened positives (test {int(old[te].sum()):,})")
    df["ACCIDENT"] = raw.astype(df["ACCIDENT"].dtype)
    return df


def prep(ym, s1, view, out):
    from ap7_features import Timer, add_oof_eb_priors, attach_incident_metadata, build_v2_targets_and_features, load_fold_dataset_v2
    from stage1 import S2_NAME
    from stage2_features import (DIRECT_COV_V2_FULL, DIRECT_COV_V2_NOHIST, NEG_SAMPLE_RATE, RNG_SEED, S1_DERIVED_V2, S1_PRED_COLS,
                                      STAGE1_TASKS_V2, compute_s1_derived_features)
    assert os.environ.get("PYTHONHASHSEED") == "0"
    timer = Timer(); out.mkdir(parents=True, exist_ok=True)
    df, _, test_end = load_fold_dataset_v2(ym, timer)
    if view == "rawlabel":
        df = raw_label(df, test_end, timer)
    df, gi = build_v2_targets_and_features(df, timer)
    df, _ = attach_incident_metadata(df, test_end, timer)
    df = add_oof_eb_priors(df, timer, target_col="ACCIDENT")
    obs = {p: df[t].to_numpy(np.float32) for t, p, *_ in STAGE1_TASKS_V2}
    feats = DIRECT_COV_V2_FULL + S1_DERIVED_V2
    if view.startswith("lag"):
        # observed H hours before the target; the same clock step H*12 positions earlier on the gap-free time axis
        h = int(view[3:]); ut = gi["unique_t"]; assert (np.diff(ut) == np.timedelta64(5, "m")).all(), "time axis has gaps"
        ti, si, pi = gi["t_idx"], gi["s_idx"], gi["p_idx"]; new = {}
        for p, v in obs.items():
            g = np.full((gi["T"], 2, gi["P"]), np.nan, np.float32); g[ti, si, pi] = v
            w = np.full(len(v), np.nan, np.float32); ok = ti >= 12 * h; w[ok] = g[ti[ok] - 12 * h, si[ok], pi[ok]]; new["lag_" + p] = w
        df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1); feats = DIRECT_COV_V2_NOHIST + list(new)
    else:
        if view == "observed":
            s = pd.DataFrame(obs, index=df.index)
        else:
            s = pd.read_parquet(s1_path(s1, ym))
            for k in ("dat", "sen", "pk", *(() if s1.endswith("_2m") else ("block_id",))):
                assert np.array_equal(s[k].to_numpy(), df[k].to_numpy()), k
            df["block_id"] = s["block_id"].to_numpy(np.int8); s = s[S1_PRED_COLS].astype(np.float32)
        df = df.drop(columns=[c for c in S1_PRED_COLS if c in df.columns])
        s.index = df.index; df = pd.concat([df, s], axis=1); del s; gc.collect()
        df = compute_s1_derived_features(df, gi, timer)
        if view == "union":
            x = {}
            for p, v in obs.items():
                x["seen_" + p] = v; x["gap_" + p] = v - df[p].to_numpy(np.float32)
            df = pd.concat([df, pd.DataFrame(x, index=df.index)], axis=1); feats = feats + list(x)
    te = df["is_test"].to_numpy() == 1
    keep = np.random.default_rng(RNG_SEED + abs(hash(S2_NAME)) % 10000).random(len(df)) < NEG_SAMPLE_RATE
    tr = (df["block_id"].to_numpy() >= 0) & ((df["ACCIDENT"].to_numpy() > 0) | keep)
    ix = np.flatnonzero(tr); ix = ix[np.argsort(df["dat"].to_numpy()[ix], kind="stable")]
    np.save(out / "X_train.npy", df[feats].iloc[ix].to_numpy(np.float32))
    np.save(out / "X_test.npy", df.loc[te, feats].to_numpy(np.float32))
    df.iloc[ix][["dat", "day_int", "pk", "block_id", "ACCIDENT"]].reset_index(drop=True).to_parquet(out / "train_keys.parquet")
    df.loc[te, f2.KEYS].reset_index(drop=True).to_parquet(out / "test_keys.parquet")
    json.dump(dict(features=feats, neg_rate=NEG_SAMPLE_RATE, n_train=len(ix), n_pos=int(df["ACCIDENT"].to_numpy()[ix].sum())), open(out / "meta.json", "w"))
    timer.log(f"PREP {s1} {view} {ym}: {len(ix):,} training rows, {len(feats)} features")


def run_shape(sen, pk, dat, y):
    """0 at the centre of each crash run, 1 at both ends (0 for a single step); NaN-free, 0 for negatives."""
    i = np.flatnonzero(y == 1); t = dat[i].astype("datetime64[m]").astype(np.int64); loc = sen[i].astype(np.int64) * 1000 + pk[i]
    o = np.lexsort((t, loc)); i, t, loc = i[o], t[o], loc[o]
    run = np.concatenate([[0], np.cumsum((np.diff(loc) != 0) | (np.diff(t) != 5))]); n = np.bincount(run)
    pos = np.arange(len(i)) - np.concatenate([[0], np.cumsum(n)[:-1]])[run]; c = (n[run] - 1) / 2.0
    out = np.zeros(len(y), np.float32); out[i] = np.where(n[run] > 1, np.abs(pos - c) / np.maximum(c, 1e-9), 0.0)
    return out, len(n)


def neighbours(s1, ym, sen, pk, dat):
    """Forecast of the four NB quantities one kilometre upstream and downstream, same instant and carriageway."""
    s = pd.read_parquet(s1_path(s1, ym), columns=["dat", "sen", "pk", *NB])
    t0 = s["dat"].to_numpy().min(); step = lambda d: ((d - t0) / np.timedelta64(5, "m")).astype(np.int64)
    T = step(s["dat"].to_numpy()); pk0 = int(s["pk"].min()); P = int(s["pk"].max()) - pk0 + 1
    out = []
    for c in NB:
        g = np.full((T.max() + 1, 2, P), np.nan, np.float32); g[T, s["sen"].to_numpy(), s["pk"].to_numpy() - pk0] = s[c].to_numpy(np.float32)
        ti, si, pi = step(dat), sen.astype(int), pk.astype(int) - pk0; own = g[ti, si, pi]
        for d in (-1, 1):                                       # upstream first; direction 1 runs with increasing kilometre
            q = pi + d * np.where(si == 1, 1, -1); ok = (q >= 0) & (q < P); v = own.copy(); v[ok] = g[ti[ok], si[ok], q[ok]]
            v = np.where(np.isfinite(v), v, own); out += [v, v - own]
    return np.stack(out, axis=1)


class Cascade:
    """BL-C16: bagged trees (1 crash : 10 normal) screen at the threshold that keeps 90 % of the crash cells of the
    training data (out-of-fold); a second tree model, which also sees the screening score, ranks what passes."""

    def __init__(self, xgb_params=None, **_):
        self.p = {k: v for k, v in (xgb_params or {}).items() if k not in ("scale_pos_weight", "scale_pos_weight_mult")}

    def _bag(self, X, y, rng, n=5):
        import xgboost as xgb
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); out = []
        for _ in range(n):
            i = np.concatenate([pos, rng.choice(neg, min(10 * len(pos), len(neg)), replace=False)])
            out.append(xgb.XGBClassifier(**self.p).fit(X[i], y[i]))
        return out

    def fit(self, X, y):
        import xgboost as xgb
        y = np.asarray(y, int); D = f2_day(X); X = X.to_numpy(np.float32); rng = np.random.default_rng(42)
        fold = np.searchsorted(np.unique(D), D) * 5 // len(np.unique(D)); s = np.zeros(len(y))
        for k in range(5):
            s[fold == k] = np.mean([m.predict_proba(X[fold == k])[:, 1] for m in self._bag(X[fold != k], y[fold != k], rng)], axis=0)
        self.thr = float(np.quantile(s[y == 1], 0.10)); q = s >= self.thr
        self.s1 = self._bag(X, y, rng)
        self.s2 = xgb.XGBClassifier(**self.p, scale_pos_weight=float((y[q] == 0).sum() / max(y[q].sum(), 1))).fit(np.c_[X[q], s[q]], y[q])
        return self

    def predict_proba(self, X):
        X = X.to_numpy(np.float32); s = np.mean([m.predict_proba(X)[:, 1] for m in self.s1], axis=0); q = s >= self.thr
        out = self.thr * s / max(self.thr, 1e-12) * 0.5                                  # screened out: below every alarm
        if q.any():
            out[q] = 0.5 + 0.5 * self.s2.predict_proba(np.c_[X[q], s[q]])[:, 1]
        out[~q] = np.minimum(out[~q], 0.5)
        return out


f2_day = None


def patch(keys, sen, s1, ym, features, token, n_tr):
    """Row information for training (index i) and test (index n_tr + j) rows, read through the DataFrame index."""
    global f2_day
    reg = f2.patch_paper_classes(keys)
    from src.models import benchmark_classifiers_mlp_family as mf, benchmark_classifiers_tree_family as tf
    from stage2_features import MONOTONE_MAP_V2
    d = pd.to_datetime(keys["dat"]); stamp = (d.dt.year * 10**8 + d.dt.month * 10**6 + d.dt.day * 10**4 + d.dt.hour * 100 + d.dt.minute).to_numpy(np.int64)
    key = lambda X: pd.Series(stamp[np.asarray(X.index)], index=X.index)                 # yyyymmddhhmm, as in the paper
    mf._timestamp_key = tf._timestamp_key = key
    day = keys["day_int"].to_numpy(np.int64); f2_day = lambda X: day[np.asarray(X.index)]
    sb = f2.blocks_by_name
    mf.split_blocks = lambda fs: {("other" if k == "weather" else k): v for k, v in sb(fs).items()}
    shape, n_runs = run_shape(sen, keys["pk"].to_numpy(), keys["dat"].to_numpy(), np.where(np.arange(len(keys)) < n_tr, keys["ACCIDENT"], 0))
    if token in ("mlp_prox", "gbdt_prox"):
        print(f"{n_runs:,} crash runs (kilometre x direction), {int((shape > 0).sum()):,} steps off-centre", flush=True)
    tf._run_weights = lambda X, y, edge=0.4: (1.0 - (1.0 - edge) * shape[np.asarray(X.index)] * (np.asarray(y) == 1)).astype(np.float32)
    mf.MLPProximity._soft_targets = lambda self, X, y: (np.asarray(y, np.float32) *
                                                        (1.0 - (1.0 - float(self.kwargs.get("edge_weight", 0.6))) * shape[np.asarray(X.index)])).astype(np.float32)
    if token == "mlp_ctx":
        nb = neighbours(s1, ym, sen, keys["pk"].to_numpy(), keys["dat"].to_numpy())

        def aug(self, X):
            self._ctx_cols = list(range(nb.shape[1])); return np.hstack([self._as_matrix(X), nb[np.asarray(X.index)]])
        mf.MLPNeighbourContext._augment = aug
    tf._RESID_CHANNELS = ("hat_speed", "hat_vol", "hat_hv_vol", "hat_hv_frac", "hat_speed_std4", "hat_p_decel", "hat_shock_up", "hat_shock_dn")
    tf.GBDTLocalResidual._keys = lambda self, X: (X["loc_id"].to_numpy().astype(int), (X["diaSem"].to_numpy().astype(int) * 24 + X["hor"].to_numpy().astype(int)))
    tf.GBDTMonotone._constraints = lambda self, fs: "(" + ",".join(str(MONOTONE_MAP_V2.get(c, 0)) for c in fs) + ")"
    reg.update(mlp_ctx=mf.MLPNeighbourContext, mlp_prox=mf.MLPProximity, mlp_devres=mf.MLPDeviationResidual, mlp_gated=mf.MLPGatedBlocks,
               gbdt_prox=tf.GBDTProximity, gbdt_resid=tf.GBDTLocalResidual, gbdt_mono=tf.GBDTMonotone, gbdt_block=tf.GBDTDayBlock, gbdt_cascade=Cascade)
    return reg


def candidates(token):
    if token == "logreg_pk_effects":                                                      # no settings to choose in the paper
        return {"default": {}}
    if token == "gbdt_cascade":
        f2.CLFS["gbdt_one_stage"] = ("BL-C6", "C2_C6_GBDT1"); return f2.candidates("gbdt_one_stage")
    f2.CLFS.update(EXTRA)
    c = f2.candidates(token)
    if token in ("gbdt_resid", "gbdt_mono", "gbdt_block"):                                # these classes do read the class-weight multiplier
        d = pd.read_csv(f2.TUNED); m = float(d[d["key"] == CLFS[token][1]].iloc[0]["selected.pos_weight_mult"])
        c["paper_tuned"]["xgb_params"]["scale_pos_weight_mult"] = m
    return c


def run(token, ym, s1, view, data, out, smoke, save_models):
    import joblib
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    out.mkdir(parents=True, exist_ok=True); meta = json.load(open(data / "meta.json")); feats = meta["features"]
    k, kt = pd.read_parquet(data / "train_keys.parquet"), pd.read_parquet(data / "test_keys.parquet")
    X, Xt = np.load(data / "X_train.npy"), np.load(data / "X_test.npy"); sen = np.r_[X[:, feats.index("sen")], Xt[:, feats.index("sen")]].astype(int)
    if view.startswith("direct"):
        from stage2_features import DIRECT_COV_V2_FULL, DIRECT_COV_V2_NOHIST
        use = DIRECT_COV_V2_FULL if view == "direct_hist" else DIRECT_COV_V2_NOHIST
        j = [feats.index(c) for c in use]; X, Xt, feats = X[:, j], Xt[:, j], use
    y, blk, n = k["ACCIDENT"].to_numpy(np.int8), k["block_id"].to_numpy(), len(k)
    allk = pd.concat([k, kt], ignore_index=True)[["dat", "day_int", "pk", "ACCIDENT"]]
    reg, t0 = patch(allk, sen, s1, ym, feats, token, n), time.time()
    cand = candidates(token); w = np.where(y == 1, 1.0, 1.0 / meta["neg_rate"])
    rows = np.arange(n) if not smoke else np.flatnonzero((y == 1) | (np.arange(n) % 40 == 0))
    frame = lambda A, i: pd.DataFrame(A, columns=feats, index=i)

    def one(b, name):
        tr, va = rows[blk[rows] != b], rows[blk[rows] == b]
        mu = np.nan_to_num(np.nanmean(X[tr], axis=0)); fill = lambda A: np.where(np.isfinite(A), A, mu).astype(np.float32)
        m = f2.fit(reg, token, cand[name], frame(fill(X[tr]), tr), y[tr])
        pv = np.asarray(m.predict_proba(frame(fill(X[va]), va)), float); ap = float(average_precision_score(y[va], pv, sample_weight=w[va]))
        print(f"[{time.time() - t0:7.0f}s] {token} {view} {s1} {ym} block {b} {name}: validation AUPRC {ap:.5f} AUROC {roc_auc_score(y[va], pv):.4f}", flush=True)

        def test():
            if save_models:
                joblib.dump(dict(model=m, fill=mu, features=feats, setting=name), out / f"model_block{b}.joblib")
            return np.asarray(m.predict_proba(frame(fill(Xt), n + np.arange(len(Xt)))), float)
        return ap, test
    first = {c: one(4, c) for c in cand}; best = max(first, key=lambda c: first[c][0])
    val, p = [first[best][0]], first[best][1]() / 5.0
    for b in range(4):
        ap, test = one(b, best); val.append(ap); p = p + test() / 5.0
    assert np.isfinite(p).all() and len(p) == len(kt)
    kt["p"] = p.astype(np.float64 if token == "gbdt_cascade" else np.float32); kt.to_parquet(out / "test.parquet", index=False); yt = kt["ACCIDENT"].to_numpy()
    res = dict(token=token, paper_id=CLFS[token][0], test_ym=ym, stage1=s1, view=view, selected=best, params=cand[best], n_features=len(feats),
               validation={c: v[0] for c, v in first.items()}, block_auprc=val, auprc=float(average_precision_score(yt, p)),
               auroc=float(roc_auc_score(yt, p)), seconds=round(time.time() - t0))
    json.dump(res, open(out / "done.json", "w"), indent=1, default=str)
    print(f"DONE {token} {view} {s1} {ym} ({best}): AUPRC={res['auprc']:.5f} AUROC={res['auroc']:.4f} [{res['seconds']}s]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-ym", type=int, required=True); ap.add_argument("--clf", nargs="*", default=[], choices=list(CLFS))
    ap.add_argument("--s1", default="gnn_gru_t18"); ap.add_argument("--view", default="forecast"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save-models", action="store_true"); ap.add_argument("--scratch", default="", help="build the matrices here and delete them at the end")
    a = ap.parse_args(); ym = a.test_ym
    base = a.view == "forecast" or a.view.startswith("direct")
    if a.scratch:
        data = Path(a.scratch) / f"{a.s1}_{a.view}_{ym}"
        if not (data / "meta.json").exists():
            prep(ym, a.s1, a.view, data)
    else:
        data = ROOT / "stage2_data" / a.s1 / f"fold_{ym}"; assert base and (data / "meta.json").exists(), data   # built by stage2.py --prep --s1
    for c in a.clf:
        o = (ROOT / "smoke" if a.smoke else ROOT) / ("stage2" if a.view == "forecast" else f"stage2_{a.view}") / a.s1 / c / f"fold_{ym}"
        run(c, ym, a.s1, a.view, data, o, a.smoke, a.save_models)
    if a.scratch:
        shutil.rmtree(data)
