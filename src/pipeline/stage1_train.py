#!/usr/bin/env python3
"""Stage-1 networks trained from the cached inputs (stage1_cache.py), held in GPU memory.

Same data, snapshots (every third 5-min step for training), batch size, 14 epochs, optimiser, loss,
validation subset and 5-block scheme as stage1.py. Writes stage1/NAME/fold_M/s1_all.parquet (training rows
out-of-fold, test rows the mean of the 5 block models); stage2_views.py --s1 NAME --clf mlp_focal then fits
the proposed Stage 2 on it (Table 2(a)).

Variants:  *_nolag  without the >=72-h traffic history (BL-F8 for geolstm)   *_2m  trained on two months only (the
submitted version's windows: the month before the test month and the test month of the previous year)
*_s1.._s3  the same configuration fitted with another seed"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import stage1 as f
from stage1_networks import NETWORKS, build_network

nf, HALF, EPOCHS = f.nf, f.HALF, f.EPOCHS
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REG, BIN = nf.N_REG, nf.N_REG + nf.N_BIN


def parse(name):
    v = dict(net=name, drop_hist=False, two_months=False, seed=nf.RNG_SEED)
    for suf, upd in (("_nolag", dict(drop_hist=True)), ("_2m", dict(two_months=True)), *((f"_s{i}", dict(seed=i)) for i in (1, 2, 3))):
        if name.endswith(suf):
            v.update(upd, net=name[: -len(suf)])
    assert v["net"] in NETWORKS, name
    return v


def two_month_blocks(unique_t, test_ym):
    """Five chronological blocks inside the paper's two training months; every other training day gets -2."""
    ts = pd.to_datetime(unique_t, unit="s"); ym = (ts.year * 100 + ts.month).to_numpy(); day = (ts.year * 10000 + ts.month * 100 + ts.day).to_numpy()
    y, m = divmod(test_ym, 100); prev = y * 100 + m - 1 if m > 1 else (y - 1) * 100 + 12
    use = np.isin(ym, [test_ym - 100, prev]); days = np.unique(day[use])
    blk = np.full(len(ts), -2, np.int8); blk[ym == test_ym] = -1
    blk[use] = np.minimum(4, np.searchsorted(days, day[use]) * 5 // len(days))
    return blk


class Data:
    def __init__(self, ym, v, dev):
        d = f.OUT / "cache" / str(ym); assert (d / "done.json").exists(), d
        z = np.load(d / "t.npz")
        self.Xr, self.Yr, self.Mr = np.load(d / "X.npy", mmap_mode="r"), np.load(d / "Y.npy"), np.load(d / "M.npy")
        cols = [str(c) for c in z["cols"]]
        self.keep = [i for i, c in enumerate(cols) if not (v["drop_hist"] and c.startswith("hist_"))]
        self.cols = [cols[i] for i in self.keep]; self.static_idx = [self.cols.index(c) for c in f.STATIC]
        self.blk = two_month_blocks(z["unique_t"], ym) if v["two_months"] else z["blk"]
        self.T, _, self.P, _ = self.Xr.shape; self.dev = dev
        self.lo, self.hi = (torch.as_tensor(z[k], dtype=torch.long, device=dev) for k in ("lo", "hi"))
        self.M = torch.as_tensor(self.Mr)                       # targets and masks stay in main memory: a batch needs a tiny slice

    def standardise(self, fit_t):
        """Fold statistics from the fitting days only; same formulas as stage1.fit_block."""
        xs = self.Xr[fit_t[::6]][..., self.keep]
        mu = np.nan_to_num(np.nanmean(xs, axis=(0, 1, 2)), nan=0.0).astype(np.float32)
        sd = np.maximum(np.nan_to_num(np.nanstd(xs, axis=(0, 1, 2)), nan=1.0), 1e-4).astype(np.float32); del xs
        X = torch.empty((self.T, 2, self.P, len(self.keep)), dtype=torch.float16, device=self.dev)
        m, s = (torch.as_tensor(a, device=self.dev) for a in (mu, sd))
        for i in range(0, self.T, 4096):
            c = torch.as_tensor(np.array(self.Xr[i:i + 4096])[..., self.keep], device=self.dev)
            X[i:i + 4096] = torch.nan_to_num((c - m) / s, nan=0.0).clamp_(-8.0, 8.0).half()
        K = self.Yr.shape[-1]; ymu, ysd = np.zeros(K, np.float32), np.ones(K, np.float32)
        for k, (_, _, kind, _) in enumerate(nf.NN_TARGETS_V2):
            if kind in ("reg", "q10"):
                a = self.Yr[fit_t[::6], :, :, k][self.Mr[fit_t[::6], :, :, k] > 0]
                if len(a) > 100:
                    ymu[k], ysd[k] = float(a.mean()), max(float(a.std()), 1e-3)
        Y = torch.empty(self.Yr.shape, dtype=torch.float16)
        for i in range(0, self.T, 16384):
            Y[i:i + 16384] = torch.as_tensor((self.Yr[i:i + 16384] - ymu) / ysd, device=self.dev).half().cpu()
        return X, Y, ymu, ysd

    def batch(self, X, pairs, off, Y=None):
        t, s = pairs[:, 0], pairs[:, 1]
        seq = torch.minimum(torch.maximum(t[:, None] + off, self.lo[t][:, None]), self.hi[t][:, None])
        x = X[seq, s[:, None]].float(); rev = s == 0
        x[rev] = x[rev].flip(2)
        if Y is None:
            return x, s
        tc, sc = t.cpu(), s.cpu()
        y, m = Y[tc, sc].to(self.dev).float(), self.M[tc, sc].to(self.dev).float()
        y[rev], m[rev] = y[rev].flip(1), m[rev].flip(1)
        return x, y, m, s


def pairs_of(t, dev):
    t = torch.as_tensor(np.asarray(t), dtype=torch.long, device=dev)
    return torch.stack([t.repeat_interleave(2), torch.arange(2, device=dev).repeat(len(t))], dim=1)


def fit_block(D, v, b, cfg, timer, epochs=EPOCHS):
    dev, amp = D.dev, D.dev.type == "cuda"
    torch.manual_seed(v["seed"]); np.random.seed(v["seed"])
    fit_t, val_t = np.flatnonzero((D.blk >= 0) & (D.blk != b)), np.flatnonzero(D.blk == b)
    X, Y, ymu, ysd = D.standardise(fit_t)
    off = torch.arange(-HALF, HALF + 1, device=dev) if cfg["window"] == "centre" else torch.arange(-2 * HALF, 1, device=dev)
    tr, va = pairs_of(fit_t[::3], dev), pairs_of(val_t[::4], dev)
    net = build_network(v["net"], len(D.keep), D.static_idx, D.P, Y.shape[-1], HALF if cfg["window"] == "centre" else 2 * HALF).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best, state, hist, t0 = np.inf, None, [], time.time()
    for ep in range(epochs):
        net.train(); order = torch.randperm(len(tr)).to(dev)
        for i in range(0, len(tr), 192):
            x, y, m, s = D.batch(X, tr[order[i:i + 192]], off, Y)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = nf.masked_multitask_loss(net(x, s), y, m)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            if scaler.is_enabled() or torch.isfinite(gn):  # off without CUDA: skip a non-finite step as the scaler does on the GPU
                scaler.step(opt)
            scaler.update()
        sched.step(); net.eval(); tot = 0.0
        with torch.no_grad():
            for i in range(0, len(va), 256):
                x, y, m, s = D.batch(X, va[i:i + 256], off, Y)
                with torch.cuda.amp.autocast(enabled=amp):
                    tot += float(nf.masked_multitask_loss(net(x, s), y, m)) * len(x)
        hist.append(round(tot / len(va), 5))
        if hist[-1] < best and np.isfinite(hist[-1]):
            best, state = tot / len(va), {k: p.detach().cpu().clone() for k, p in net.state_dict().items()}
    assert state is not None, f"block {b}: validation loss never finite ({hist})"
    timer.log(f"  block {b} {cfg['window']} lr={cfg['lr']:g} seed={v['seed']}: best_val={best:.4f} at epoch {int(np.argmin(hist)) + 1}/{epochs} "
              f"[{time.time() - t0:.0f}s, GPU peak {torch.cuda.max_memory_reserved() / 2**30 if amp else 0:.1f} GiB]")
    net.load_state_dict(state); net.eval()

    def predict(t):
        pr = pairs_of(t, dev); out = np.zeros((len(pr), D.P, Y.shape[-1]), np.float32)
        with torch.no_grad():
            for i in range(0, len(pr), 256):
                x, s = D.batch(X, pr[i:i + 256], off)
                with torch.cuda.amp.autocast(enabled=amp):
                    o = net(x, s)
                o = o.float(); o[..., REG:BIN] = torch.sigmoid(o[..., REG:BIN].clamp(-15.0, 15.0))
                o = o * torch.as_tensor(ysd, device=dev) + torch.as_tensor(ymu, device=dev)
                rev = s == 0; o[rev] = o[rev].flip(1)
                out[i:i + len(o)] = o.cpu().numpy()
        return out.reshape(len(t), 2, D.P, -1)
    return best, hist, predict, val_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True); ap.add_argument("--test-ym", type=int, required=True); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="the four settings of stage1.py --pilot, on the cached inputs (use --test-ym 202505)")
    a = ap.parse_args(); v = parse(a.arch); timer = f.Timer()
    if a.pilot:
        assert a.test_ym == 202505
        D, res = Data(a.test_ym, v, DEV), []
        for c in f.PILOT_GRID:
            best, hist, *_ = fit_block(D, v, 4, c, timer); res.append(dict(**c, best_val=best, history=hist)); gc.collect(); torch.cuda.empty_cache()
        sel = min(res, key=lambda q: q["best_val"])
        json.dump(dict(arch=a.arch, data="before 2025-05-01, fit blocks 0-3, scored on block 4", results=res,
                       selected=dict(window=sel["window"], lr=sel["lr"])), open(f.OUT / f"pilot_{a.arch}.json", "w"), indent=1)
        timer.log(f"PILOT {a.arch}: {sel['window']} lr={sel['lr']:g} (val {sel['best_val']:.4f})"); return
    cfg = f.PRESET.get(v["net"]) or json.load(open(f.OUT / f"pilot_{v['net']}.json"))["selected"]
    out = (f.OUT / "smoke" if a.smoke else f.OUT) / "stage1" / a.arch / f"fold_{a.test_ym}"; out.mkdir(parents=True, exist_ok=True)
    D = Data(a.test_ym, v, DEV); timer.log(f"{a.arch} {a.test_ym}: {v} {cfg}, {len(D.keep)} inputs")
    grid, te_t, acc, logs = np.full((D.T, 2, D.P, 16), np.nan, np.float32), np.flatnonzero(D.blk == -1), 0.0, []
    for b in range(5):
        best, hist, predict, val_t = fit_block(D, v, b, cfg, timer, 1 if a.smoke else EPOCHS)
        grid[val_t] = predict(val_t); acc = acc + predict(te_t) / 5.0
        logs.append(dict(block=b, best_val=best, history=hist)); del predict; gc.collect(); torch.cuda.empty_cache()
    grid[te_t] = acc
    k = pd.read_parquet(f.OUT / "cache" / str(a.test_ym) / "keys.parquet")
    ix = tuple(k[c].to_numpy() for c in ("t_ix", "s_ix", "p_ix"))
    o = k[["dat", "sen", "pk"]].copy(); o["block_id"] = D.blk[ix[0]]
    for j, (_, pc, kind, _) in enumerate(nf.NN_TARGETS_V2):
        z = grid[(*ix, j)]; o[pc] = np.clip(z, 1e-6, 1 - 1e-6) if kind == "bin" else z
    assert np.isfinite(o.loc[o["block_id"] >= -1, list(nf_cols())].to_numpy()).all(), "non-finite forecast"
    o.to_parquet(out / "s1_all.parquet", index=False, compression="zstd")
    json.dump(dict(arch=a.arch, variant=v, config=cfg, log=logs), open(out / "stage1_fit.json", "w"), indent=1)
    for c, j in (("hat_speed", 0), ("hat_vol", 1)):
        y, p = D.Yr[te_t][..., j].ravel(), grid[te_t][..., j].ravel()
        timer.log(f"  test {c}: R2={1 - np.mean((y - p) ** 2) / np.var(y):.4f}")
    timer.log(f"STAGE1 DONE {a.arch} {a.test_ym}")


def nf_cols():
    return [t[1] for t in nf.NN_TARGETS_V2]


if __name__ == "__main__":
    main()
