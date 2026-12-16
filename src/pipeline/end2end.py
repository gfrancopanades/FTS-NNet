#!/usr/bin/env python3
"""End-to-end crash networks (BL-E0, E1, E3, E4, E5, E6, E12, E13): one network, no forecast in between.

One network reads the 48 five-minute steps before the target step and returns the crash score. The classes are in
src/models/benchmark_end2end.py. Same days, blocks and negative-sampling rate as the other arms, and the conditions of
the proposed Stage 2: the five empirical-Bayes crash rates of the target interval as extra static inputs (the values each
Stage-2 row receives; written by end2end_crash_rates.py) and the focal loss of the proposed classifier (alpha 0.25,
gamma 2, its default setting); AdamW and learning-rate schedule as in the submitted version.

  e4_lstm_cov, e5_transformer_cov           calendar, weather, road, mobility (known 72 h ahead)
  e6_lstm_lag, e12_transformer_lag          the same + the >=72-h traffic history
  e13_transformer_fcst                      the same + the GNN-GRU forecast of the 16 traffic quantities (a Transformer Stage 2);
                                            its window ends AT the target step, whose forecast exists 72 h ahead
  e0_transformer_obs, e1_msgnn_obs, e3_lstm_obs   the same as e4 + speed, flow and heavy-vehicle share observed up to
                                            5 min before the target: a real-time reference, not a 72-h forecast

Two learning rates (3e-4, the submitted version's, and 1e-4) are compared on block 4; the better one is fitted on all
five blocks. BL-E1 builds its two graphs inside each snapshot (the class builds them across the whole minibatch).
Results: <run root>/benchmark/e2e/<arm>/fold_<M>.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

import stage1 as f
from settings import REFIT, epochs as _cap
from stage1_train import DEV, Data

ARMS = {"e4_lstm_cov": ("e2e_lstm", "cov", "BL-E4"), "e5_transformer_cov": ("e2e_transformer", "cov", "BL-E5"), "e6_lstm_lag": ("e2e_lstm", "lag", "BL-E6"), "e12_transformer_lag": ("e2e_transformer", "lag", "BL-E12"), "e13_transformer_fcst": ("e2e_transformer", "fcst", "BL-E13"),
        "e0_transformer_obs": ("e2e_transformer", "obs", "BL-E0"), "e1_msgnn_obs": ("e2e_msgnn", "obs", "BL-E1"), "e3_lstm_obs": ("e2e_lstm", "obs", "BL-E3")}
L, EPOCHS, PATIENCE, NEG = 48, _cap(15), 4, 0.15
ALPHA, GAMMA = 0.25, 2.0     # focal loss of the proposed classifier (src/models/benchmark_classifiers._FocalLoss, default setting)
N_EB = 5
S1_FCST = REFIT   # BL-E13 reads the second fit of the proposed forecaster (settings.REFIT), as Tables S5b, S11 and S12


def forecast_grid(ym, D):
    """Stage-1 forecast on the (T, 2, P, 16) grid: out-of-fold on the training days, mean of the 5 block models on the test month."""
    import pyarrow.parquet as pq
    src = f.OUT / "stage1" / S1_FCST / f"fold_{ym}" / "s1_all.parquet"
    hat = [c for c in pq.ParquetFile(src).schema_arrow.names if c.startswith("hat_")]; assert len(hat) == 16, hat
    s = pd.read_parquet(src, columns=["dat", "sen", "pk", *hat])
    k = pd.read_parquet(f.OUT / "cache" / str(ym) / "keys.parquet", columns=["dat", "sen", "pk", "t_ix", "s_ix", "p_ix"])
    for c in ("dat", "sen", "pk"):
        assert np.array_equal(s[c].to_numpy(), k[c].to_numpy()), c
    G = np.full((D.T, 2, D.P, 16), np.nan, np.float32)
    G[k["t_ix"].to_numpy(), k["s_ix"].to_numpy(), k["p_ix"].to_numpy()] = s[hat].to_numpy(np.float32)
    print(f"forecast {S1_FCST}: {len(s):,} rows, finite share {np.isfinite(G).mean():.4f}", flush=True)
    return G


def eb_grid(ym, D):
    """log of the five crash rates on the (T, 2, P, 5) grid; cells outside keys.parquet stay NaN (filled with the mean after scaling)."""
    e = np.load(f.OUT / "e2e_inputs" / f"eb_{ym}.npy")
    k = pd.read_parquet(f.OUT / "cache" / str(ym) / "keys.parquet", columns=["t_ix", "s_ix", "p_ix"]); assert len(e) == len(k) and np.isfinite(e).all()
    G = np.full((D.T, 2, D.P, N_EB), np.nan, np.float32)
    G[k["t_ix"].to_numpy(), k["s_ix"].to_numpy(), k["p_ix"].to_numpy()] = np.log(np.maximum(e, 0.0) + 1e-6)
    print(f"crash rates: {len(e):,} rows, grid share {np.isfinite(G[..., 0]).mean():.4f}", flush=True)
    return G


def focal(z, y):
    """Element-wise focal loss, as src/models/benchmark_classifiers._FocalLoss before its mean."""
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none"); p = torch.sigmoid(z)
    pt = torch.where(y >= 0.5, p, 1 - p).clamp(1e-6, 1.0); at = torch.where(y >= 0.5, torch.full_like(y, ALPHA), torch.full_like(y, 1 - ALPHA))
    return at * (1 - pt) ** GAMMA * bce


def build(arch, n_in, n_static, pos_weight, P):
    from src.models.benchmark_end2end import MSGNNCrashPredictor, build_end2end
    if arch != "e2e_msgnn":
        return build_end2end(arch, input_size=n_in, num_pks=2 * P, static_feature_dim=n_static, pos_weight=pos_weight)

    class Snapshot(MSGNNCrashPredictor):
        def build_highway_graph(self, pk_ids, sen, device):
            B = len(pk_ids) // P; i = torch.arange(P - 1, device=device)
            e = torch.cat([torch.stack([i, i + 1]), torch.stack([i + 1, i])], 1)
            return e.repeat(1, B) + (torch.arange(B, device=device) * P).repeat_interleave(e.shape[1])

        def _similarity_edges(self, h):
            B = len(h) // P; hn = F.normalize(h.float(), dim=-1).view(B, P, -1)
            idx = (hn @ hn.transpose(1, 2)).topk(self.sim_topk + 1, dim=2).indices
            off = (torch.arange(B, device=h.device) * P)[:, None, None]
            src = (torch.arange(P, device=h.device)[None, :, None] + off).expand_as(idx)
            return torch.stack([src.reshape(-1), (idx + off).reshape(-1)])
    return Snapshot(input_size=n_in, num_pks=2 * P, static_feature_dim=n_static, pos_weight=pos_weight)


class Cells:
    """Windows of single cells; for the graph network, of whole snapshots (P cells each, in road order)."""

    def __init__(self, D, X, feats, obs, eb, end=0):
        self.D, self.X, self.feats, self.obs, self.eb = D, X, feats, obs, eb
        self.off = torch.arange(-L + end, end, device=D.dev); self.st = torch.as_tensor(D.static_idx, device=D.dev)

    def __call__(self, t, s, p):
        seq = (t[:, None] + self.off).clamp(min=0)
        x = self.X[seq, s[:, None], p[:, None]].float(); st = torch.cat([x[:, -1, self.st], self.eb[t, s, p].float()], -1)   # crash rates of the target interval
        x = x[..., self.feats]
        if self.obs is not None:
            x = torch.cat([x, self.obs[seq, s[:, None], p[:, None]].float()], -1)
        return x, s * self.D.P + p, st, s


def fit(D, arch, kind, b, lr, acc, timer, epochs, seed=42, fc=None, ebg=None):
    dev = D.dev; torch.manual_seed(seed); np.random.seed(seed); graph = arch == "e2e_msgnn"; P = D.P
    fit_t, val_t = np.flatnonzero((D.blk >= 0) & (D.blk != b)), np.flatnonzero(D.blk == b)
    X, Y, _, _ = D.standardise(fit_t)
    feats = torch.as_tensor([i for i, c in enumerate(D.cols) if i not in D.static_idx and (kind in ("lag", "fcst") or not c.startswith("hist_"))], device=dev)
    if kind == "obs":
        obs = Y[..., [0, 1, 3]].to(dev)                                            # speed, flow, heavy-vehicle share
    elif kind == "fcst":                                                           # fold statistics from the fitting days only
        a = fc[fit_t[::6]]; mu, sd = np.nanmean(a, axis=(0, 1, 2)), np.maximum(np.nanstd(a, axis=(0, 1, 2)), 1e-4); del a
        obs = torch.nan_to_num(torch.as_tensor((fc - mu) / sd), nan=0.0).clamp_(-8.0, 8.0).half().to(dev)
    else:
        obs = None
    del Y
    a = ebg[fit_t[::6]]; mu, sd = np.nanmean(a, axis=(0, 1, 2)), np.maximum(np.nanstd(a, axis=(0, 1, 2)), 1e-4); del a   # fitting days only
    eb = torch.nan_to_num(torch.as_tensor((ebg - mu) / sd), nan=0.0).clamp_(-8.0, 8.0).half().to(dev)
    cells = Cells(D, X, feats, obs, eb, end=1 if kind == "fcst" else 0); rng = np.random.default_rng(seed); keep = rng.random(acc.shape) < NEG

    def sample(ts):
        m = np.zeros(acc.shape, bool); m[ts] = True; m &= (acc > 0) | keep
        return m
    mtr, mva = sample(fit_t), sample(val_t); npos, nneg = int(acc[mtr].sum()), int((acc[mtr] == 0).sum())
    net = build(arch, len(feats) + (obs.shape[-1] if obs is not None else 0), len(D.static_idx) + N_EB, 1.0, P).to(dev)   # pos_weight unused: focal loss below
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3); scaler = torch.cuda.amp.GradScaler()
    ACC = torch.as_tensor(acc, device=dev).float(); kp = torch.arange(P, device=dev)
    if graph:                                                                      # a snapshot = P cells; its loss counts the sampled cells only
        MT = torch.as_tensor(mtr, device=dev)
        snap = np.argwhere(mtr.any(2)); has = acc[snap[:, 0], snap[:, 1]].any(1); snap = snap[has | (rng.random(len(snap)) < NEG)]
        has = acc[snap[:, 0], snap[:, 1]].any(1); snap = torch.as_tensor(np.c_[snap, has], device=dev)
        items, bs = snap, 12
    else:
        items, bs = torch.as_tensor(np.argwhere(mtr), device=dev), 1024
    va = torch.as_tensor(np.argwhere(mva), device=dev); yva = ACC[va[:, 0], va[:, 1], va[:, 2]].cpu().numpy(); wva = np.where(yva > 0, 1.0, 1.0 / NEG)

    def score(idx):
        net.eval(); out = np.empty(len(idx), np.float32)
        with torch.no_grad(), torch.cuda.amp.autocast():
            if graph:
                key = idx[:, 0] * 2 + idx[:, 1]; u, inv = torch.unique(key, return_inverse=True); z = torch.empty((len(u), P), device=dev)
                for i in range(0, len(u), 40):
                    q = u[i:i + 40]; z[i:i + 40] = net(*cells((q // 2).repeat_interleave(P), (q % 2).repeat_interleave(P), kp.repeat(len(q)))).float().view(-1, P)
                return torch.sigmoid(z[inv, idx[:, 2]].double()).cpu().numpy()
            for i in range(0, len(idx), 8192):
                c = idx[i:i + 8192]; out[i:i + 8192] = net(*cells(c[:, 0], c[:, 1], c[:, 2])).float().cpu().numpy()
        return 1.0 / (1.0 + np.exp(-out.astype(np.float64)))
    best, state, hist, bad, t0 = -1.0, None, [], 0, time.time()
    for ep in range(epochs):
        net.train(); order = torch.randperm(len(items), device=dev)
        for i in range(0, len(items), bs):
            c = items[order[i:i + bs]]
            if graph:
                t, s, p = c[:, 0].repeat_interleave(P), c[:, 1].repeat_interleave(P), kp.repeat(len(c))
                # snapshots without a crash were drawn at 15 % and count every cell; snapshots with one count crash cells + 15 % of the rest
                w = torch.where(c[:, 2].repeat_interleave(P) > 0, MT[t, s, p].float(), torch.ones(len(t), device=dev))
            else:
                t, s, p = c[:, 0], c[:, 1], c[:, 2]; w = torch.ones(len(t), device=dev)
            y = ACC[t, s, p]; opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                z = net(*cells(t, s, p))
            loss = (focal(z.float(), y) * w).sum() / w.sum().clamp(min=1)
            scaler.scale(loss).backward(); scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if scaler.is_enabled() or torch.isfinite(gn):  # off without CUDA: skip a non-finite step as the scaler does on the GPU
                scaler.step(opt)
            scaler.update()
        ap = float(average_precision_score(yva, score(va), sample_weight=wva)); hist.append(round(ap, 5)); sched.step(ap)
        if ap > best:
            best, bad, state = ap, 0, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(state)
    timer.log(f"  {arch} {kind} block {b} lr={lr:g}: validation AUPRC {best:.5f} at epoch {int(np.argmax(hist)) + 1}/{len(hist)}, {len(feats)} inputs + {N_EB} crash rates, focal loss "
              f"[{time.time() - t0:.0f}s, GPU peak {(torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0):.1f} GiB]")
    return best, hist, score


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True, choices=list(ARMS)); ap.add_argument("--test-ym", type=int, required=True)
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); arch, kind, pid = ARMS[a.arm]; ym = a.test_ym; timer = f.Timer()
    out = (f.OUT / "smoke" if a.smoke else f.OUT) / "e2e" / a.arm / f"fold_{ym}"; out.mkdir(parents=True, exist_ok=True)
    D = Data(ym, dict(drop_hist=kind not in ("lag", "fcst"), two_months=False), DEV)
    fc = forecast_grid(ym, D) if kind == "fcst" else None
    ebg = eb_grid(ym, D)
    acc = np.load(f.OUT / "cache" / str(ym) / "acc.npy"); ep = 1 if a.smoke else EPOCHS
    k = pd.read_parquet(f.OUT / "cache" / str(ym) / "keys.parquet"); k = k[k["block_id"] == -1]
    kt = pd.read_parquet(f.OUT / "stage2_data" / "gnn_gru_t18" / f"fold_{ym}" / "test_keys.parquet")   # the test rows, written by stage2.py --prep
    assert np.array_equal(k["dat"].to_numpy(), kt["dat"].to_numpy()) and np.array_equal(k["pk"].to_numpy(), kt["pk"].to_numpy()) and np.array_equal(k["sen"].to_numpy(), kt["sen"].to_numpy())
    te = torch.as_tensor(k[["t_ix", "s_ix", "p_ix"]].to_numpy(np.int64), device=D.dev)
    first = {}
    for lr in (3e-4, 1e-4):
        v, h, score = fit(D, arch, kind, 4, lr, acc, timer, ep, fc=fc, ebg=ebg); first[lr] = (v, h, score(te)); del score; torch.cuda.empty_cache()
    lr = max(first, key=lambda q: first[q][0]); val, p = [first[lr][0]], first[lr][2] / 5.0
    for b in range(4):
        v, h, score = fit(D, arch, kind, b, lr, acc, timer, ep, fc=fc, ebg=ebg); val.append(v); p = p + score(te) / 5.0; del score; torch.cuda.empty_cache()
    assert np.isfinite(p).all(); kt["p"] = p.astype(np.float32); kt.to_parquet(out / "test.parquet", index=False); y = kt["ACCIDENT"].to_numpy()
    res = dict(token=a.arm, paper_id=pid, loss=f"focal(alpha={ALPHA}, gamma={GAMMA})", crash_rates=N_EB, architecture=arch, inputs=kind, test_ym=ym, lr=lr, validation={str(q): v[0] for q, v in first.items()}, block_auprc=val,
               auprc=float(average_precision_score(y, p)), auroc=float(roc_auc_score(y, p)))
    json.dump(res, open(out / "done.json", "w"), indent=1); timer.log(f"DONE {a.arm} {ym} (lr {lr:g}): AUPRC={res['auprc']:.5f} AUROC={res['auroc']:.4f}")


if __name__ == "__main__":
    main()
