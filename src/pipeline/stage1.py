#!/usr/bin/env python3
"""Stage-1 forecasters of Table 2(a): pilots, the historical average and the CPU training path.

Every Stage-1 model gets the same rows, the same >=72-h admissible inputs, the same 16 heads, masked loss,
5 chronological blocks, 14 epochs and optimiser; its forecast feeds the same Stage 2 (stage2.py / stage2_views.py).

  --arch NAME --pilot      4 settings (window x learning rate) fitted on blocks 0-3 of the May-2025 training data
                           (everything before 2025-05-01) and scored on block 4. The best one is frozen in
                           pilot_NAME.json and used for all five test months (the six baseline forecasters).
  --arch NAME --test-ym M  full run of one test month: historical_average (weekday x 5-min profile of each head per
                           kilometre and direction) or a network (stage1_train.py is the faster GPU path for networks).
  gnn_gru keeps its setting before the search (centred window, 1.2e-3); the searched setting of the proposed
  GNN-GRU is fitted by stage1_search.py.
Writes stage1/NAME/fold_M/s1_all.parquet (training rows out-of-fold, test rows the mean of the 5 block models)
and done.json (Stage-1 error on the test month).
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
import torch
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
import gnn_gru as nf  # noqa: E402
from ap7_features import (NEW_GEOM_COLS, Timer, build_v2_targets_and_features, load_fold_dataset_v2)  # noqa: E402
from settings import BASE, BENCH, epochs as _cap  # noqa: E402
from stage1_networks import NETWORKS, build_network  # noqa: E402

OUT = BENCH
FROZEN = 20250509            # pseudo-month: trained on data before 1 May 2025, then scored unchanged on May-September
import ap7_features as _c  # noqa: E402
_c.FOLD_DATES[FROZEN] = ("2025-05-01", "2025-10-01")
EPOCHS, HALF = _cap(14), 6
S2_NAME = "FAIR_LGBM_SPF"                     # one name for all Stage-2 arms: it seeds their fixed negative subsample
PRESET = {"gnn_gru": dict(window="centre", lr=1.2e-3)}
PRESET["gnn_lstm_swap"] = PRESET["gnn_gru"]   # only the recurrent cell differs
PILOT_GRID = [dict(window=w, lr=lr) for w in ("centre", "past") for lr in (1.2e-3, 3e-4)]
SAVED = {   # forecasts written by another script: the GNN-GRU at its setting before the search (gnn_gru.py)
    "gnn_gru_saved": lambda ym: BASE / "gnn_gru" / f"fold_{ym}" / "s1_all.parquet",
}
STATIC = ["car", "ang_curv", "ang_pend_pos", "ang_pend_neg", "v_ff_static", "cap_static", *NEW_GEOM_COLS]


class Windows(nf.MaskedCorridorWindowDataset):
    """Same snapshots; the 13 steps are t-6..t+6 ('centre') or t-12..t ('past'), clamped to the day."""

    def __init__(self, *a, window="centre"):
        super().__init__(*a)
        self.off = np.arange(-HALF, HALF + 1) if window == "centre" else np.arange(-2 * HALF, 1)

    def __getitem__(self, idx):
        t, s = int(self.indices[idx, 0]), int(self.indices[idx, 1])
        seq = np.clip(t + self.off, int(self.day_lo_t[t]), int(self.day_hi_t[t]))
        x, y, m = self.X[seq, s], self.Y[t, s], self.M[t, s]
        if s == 0:
            x, y, m = x[:, ::-1].copy(), y[::-1].copy(), m[::-1].copy()
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m), s


class Grids:
    def __init__(self, df, gi):
        df["hist_avail"] = np.isfinite(df["hist_lag7d_speed"].to_numpy()).astype(np.float32)
        self.cols = nf.NN_FEAT_COLS_V2 + ["hist_avail"]
        self.static_idx = [self.cols.index(c) for c in STATIC]
        T, P = gi["T"], gi["P"]
        self.T, self.P, self.ix = T, P, (gi["t_idx"], gi["s_idx"], gi["p_idx"])
        self.lo, self.hi = gi["day_lo_t"], gi["day_hi_t"]
        K = len(nf.NN_TARGETS_V2)
        self.X = np.full((T, 2, P, len(self.cols)), np.nan, np.float32)
        for c, col in enumerate(self.cols):
            self.X[(*self.ix, c)] = df[col].to_numpy(np.float32)
        self.Y, self.M = np.zeros((T, 2, P, K), np.float32), np.zeros((T, 2, P, K), np.float32)
        ok = {"spd": (df["speed_imputation"].to_numpy() == 0), "int": (df["intensity_imputation"].to_numpy() == 0)}
        for k, (tc, _, _, mk) in enumerate(nf.NN_TARGETS_V2):
            self.Y[(*self.ix, k)] = df[tc].to_numpy(np.float32)
            self.M[(*self.ix, k)] = ok[mk]
        self.blk = np.full(T, -1, np.int8)
        self.blk[self.ix[0]] = df["block_id"].to_numpy(np.int8)


def fit_block(g, arch, b, window, lr, timer, epochs=EPOCHS):
    """Train on blocks != b, early-stop on b. Returns (best val loss, log, predictor)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.manual_seed(nf.RNG_SEED); np.random.seed(nf.RNG_SEED)
    tr_t = np.flatnonzero(g.blk >= 0)
    fit_t, val_t = tr_t[g.blk[tr_t] != b], tr_t[g.blk[tr_t] == b]
    xs = g.X[fit_t[::6]]
    mu = np.nan_to_num(np.nanmean(xs, axis=(0, 1, 2), keepdims=True), nan=0.0).astype(np.float32)
    sd = np.maximum(np.nan_to_num(np.nanstd(xs, axis=(0, 1, 2), keepdims=True), nan=1.0), 1e-4).astype(np.float32)
    del xs
    X = np.clip(np.nan_to_num((g.X - mu) / sd, nan=0.0), -8.0, 8.0).astype(np.float32)
    K = g.Y.shape[-1]
    ymu, ysd = np.zeros((1, 1, 1, K), np.float32), np.ones((1, 1, 1, K), np.float32)
    for k, (_, _, kind, _) in enumerate(nf.NN_TARGETS_V2):
        if kind in ("reg", "q10"):
            v = g.Y[fit_t[::6], :, :, k][g.M[fit_t[::6], :, :, k] > 0.5]
            if len(v) > 100:
                ymu[..., k], ysd[..., k] = float(v.mean()), max(float(v.std()), 1e-3)
    Y = ((g.Y - ymu) / ysd).astype(np.float32)
    pairs = lambda t: np.array([(i, s) for i in t for s in (0, 1)], np.int32)
    dl = lambda t, bs, sh: DataLoader(Windows(X, Y, g.M, pairs(t), g.lo, g.hi, window=window), batch_size=bs, shuffle=sh,
                                      num_workers=3, pin_memory=amp)
    tr, va = dl(fit_t[::3], 192, True), dl(val_t[::4], 256, False)
    read = HALF if window == "centre" else 2 * HALF
    net = build_network(arch, X.shape[-1], g.static_idx, g.P, K, read).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best, state, hist, t0 = np.inf, None, [], time.time()
    for ep in range(epochs):
        net.train()
        for x, y, m, s in tr:
            x, y, m, s = (v.to(dev, non_blocking=True) for v in (x, y, m, s))
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = nf.masked_multitask_loss(net(x, s), y, m)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            if scaler.is_enabled() or torch.isfinite(gn):  # off without CUDA: skip a non-finite step as the scaler does on the GPU
                scaler.step(opt)
            scaler.update()
        sched.step()
        net.eval(); tot = n = 0
        with torch.no_grad():
            for x, y, m, s in va:
                with torch.cuda.amp.autocast(enabled=amp):
                    tot += float(nf.masked_multitask_loss(net(x.to(dev), s.to(dev)), y.to(dev), m.to(dev))) * len(x)
                n += len(x)
        hist.append(round(tot / n, 5))
        if tot / n < best:
            best, state = tot / n, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    assert state is not None, f"{arch} block {b}: the validation loss was never finite ({hist})"
    timer.log(f"  {arch} block {b} {window} lr={lr:g}: best_val={best:.4f} at epoch {int(np.argmin(hist)) + 1}/{epochs} [{time.time() - t0:.0f}s]")
    net.load_state_dict(state); net.eval()

    def predict(t):
        out = np.zeros((len(t), 2, g.P, K), np.float32); i = 0
        with torch.no_grad():
            for x, _, _, s in dl(t, 256, False):
                with torch.cuda.amp.autocast(enabled=amp):
                    o = net(x.to(dev), s.to(dev))
                o = o.float().cpu().numpy()
                a, z = nf.N_REG, nf.N_REG + nf.N_BIN
                o[..., a:z] = 1.0 / (1.0 + np.exp(-np.clip(o[..., a:z], -15.0, 15.0)))
                o = o * ysd[0, 0] + ymu[0, 0]
                s = s.numpy(); o[s == 0] = o[s == 0][:, ::-1]
                out.reshape(-1, g.P, K)[i:i + len(o)] = o; i += len(o)
        return out
    return best, hist, predict, val_t


def network_forecasts(g, arch, cfg, timer, epochs=EPOCHS):
    te_t = np.flatnonzero(g.blk < 0)
    grid, acc, logs = np.zeros_like(g.Y), 0.0, []
    for b in range(5):
        best, hist, predict, val_t = fit_block(g, arch, b, cfg["window"], cfg["lr"], timer, epochs)
        grid[val_t] = predict(val_t)
        acc = acc + predict(te_t) / 5.0
        logs.append(dict(block=b, best_val=best, history=hist))
        del predict; gc.collect(); torch.cuda.empty_cache()
    grid[te_t] = acc
    return grid, logs


def historical_average(g, df, timer):
    day = df["day_int"].to_numpy(); t_day = np.zeros(g.T, np.int64); t_day[g.ix[0]] = day
    slot = np.zeros(g.T, np.int64); slot[g.ix[0]] = df["hor"].to_numpy(np.int64) * 12 + df["5min"].to_numpy(np.int64) // 5
    dow = pd.to_datetime(pd.Series(t_day).astype(str)).dt.dayofweek.to_numpy()
    grp = dow * 288 + slot
    grid = np.zeros_like(g.Y)
    for b in list(range(5)) + [-1]:
        fit = (g.blk >= 0) & (g.blk != b)
        prof = np.zeros((7 * 288, *g.Y.shape[1:]), np.float32)
        y = np.where(g.M[fit] > 0.5, g.Y[fit], np.nan); gf = grp[fit]
        overall = np.nan_to_num(np.nanmean(y[::7], axis=0))
        order = np.argsort(gf, kind="stable"); cut = np.searchsorted(gf[order], np.arange(7 * 288 + 1))
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore")
            for i in range(7 * 288):
                v = y[order[cut[i]:cut[i + 1]]]
                if len(v):
                    prof[i] = np.nanmean(v, axis=0)
                    prof[i, ..., 15] = np.nanquantile(v[..., 15], 0.10, axis=0)
                prof[i] = np.where(np.isfinite(prof[i]) & (len(v) > 0), prof[i], overall)
        out = g.blk == b if b >= 0 else g.blk < 0
        grid[out] = prof[grp[out]]
    timer.log("  historical average profiles done")
    return grid


def stage1_metrics(df, hats, te):
    rows = []
    for tc, pc, kind, mk in nf.NN_TARGETS_V2:
        y, p = df.loc[te, tc].to_numpy(np.float32), hats[pc][te]
        ok = df.loc[te, "speed_imputation" if mk == "spd" else "intensity_imputation"].to_numpy() == 0
        r = dict(head=pc, kind=kind, n=len(y))
        if kind == "reg":
            r.update(r2=float(r2_score(y, p)), rmse=float(np.sqrt(np.mean((y - p) ** 2))), mae=float(np.abs(y - p).mean()),
                     clean_r2=float(r2_score(y[ok], p[ok])))
        elif kind == "bin":
            r.update(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)), prevalence=float(y.mean()))
        else:
            r.update(pinball=float(np.mean(np.maximum(0.10 * (y - p), -0.90 * (y - p)))), coverage=float((y <= p).mean()))
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--test-ym", type=int, default=202505)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 epoch, output under smoke/")
    a = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "run with PYTHONHASHSEED=0"
    root = OUT / "smoke" if a.smoke else OUT
    assert a.arch in [*NETWORKS, "historical_average"], a.arch
    timer = Timer(); root.mkdir(parents=True, exist_ok=True)
    epochs = 1 if a.smoke else EPOCHS
    ym = 202505 if a.pilot else a.test_ym
    pilot_file = root / f"pilot_{a.arch}.json"
    cfg = PRESET.get(a.arch)
    if a.arch in NETWORKS and cfg is None and not a.pilot:
        cfg = json.load(open(pilot_file))["selected"]

    df, _, test_end = load_fold_dataset_v2(ym, timer)
    df, gi = build_v2_targets_and_features(df, timer)
    g = Grids(df, gi)
    if a.pilot:
        del df; gc.collect()
        res = []
        for c in PILOT_GRID:
            best, hist, *_ = fit_block(g, a.arch, 4, c["window"], c["lr"], timer, epochs)
            res.append(dict(**c, best_val=best, history=hist)); gc.collect(); torch.cuda.empty_cache()
        sel = min(res, key=lambda r: r["best_val"])
        json.dump(dict(arch=a.arch, data="before 2025-05-01, fit blocks 0-3, scored on block 4", results=res,
                       selected=dict(window=sel["window"], lr=sel["lr"])), open(pilot_file, "w"), indent=1)
        timer.log(f"PILOT {a.arch}: {sel['window']} lr={sel['lr']:g} (val {sel['best_val']:.4f})")
        return

    out = root / "stage1" / a.arch / f"fold_{ym}"; out.mkdir(parents=True, exist_ok=True)
    te, logs = df["is_test"].to_numpy() == 1, None
    grid, logs = (historical_average(g, df, timer), None) if a.arch == "historical_average" else \
        network_forecasts(g, a.arch, cfg, timer, epochs)
    hats = {}
    for k, (_, pc, kind, _) in enumerate(nf.NN_TARGETS_V2):
        v = grid[(*g.ix, k)]
        hats[pc] = np.clip(v, 1e-6, 1 - 1e-6) if kind == "bin" else v
    del g, grid; gc.collect()
    assert all(np.isfinite(v).all() for v in hats.values()), "non-finite Stage-1 forecast"
    s1 = stage1_metrics(df, hats, te)
    for r in s1:
        timer.log("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{v}" for k, v in r.items() if k != "n"))
    cols = [t[1] for t in nf.NN_TARGETS_V2]                       # training rows out-of-fold, test rows 5-block mean
    pd.concat([df[["dat", "sen", "pk", "block_id"]], pd.DataFrame({c: hats[c].astype(np.float32) for c in cols}, index=df.index)],
              axis=1).to_parquet(out / "s1_all.parquet", index=False, compression="zstd")
    json.dump(dict(arch=a.arch, test_ym=ym, config=cfg, epochs=epochs, stage1=s1, stage1_log=logs), open(out / "done.json", "w"), indent=1, default=float)
    timer.log(f"DONE {a.arch} {ym}")


if __name__ == "__main__":
    main()
