#!/usr/bin/env python3
"""GNN-GRU Stage 1 at its setting before the search ("GNN-GRU, setting before the search" in Table 2(a)).

The corridor network (MultiScaleCorridorGNNV2: directed graph layers along the kilometre axis, bidirectional GRU,
kilometre-post embedding) with 16 heads: 10 regression, 5 breakdown probabilities and the 10 % speed quantile, trained with
a masked multi-task loss (imputed detector readings give no gradient). Inputs: calendar, mobility, 72-h weather forecast,
static road geometry and traffic recorded >= 72 h earlier; no crash data. Five chronological blocks: training rows get
out-of-fold forecasts, the test month the mean of the five block models.

This module also holds the network, dataset and loss that stage1_networks.py / stage1_search.py reuse; the searched
setting (the proposed gnn_gru_t18) is fitted by stage1_search.py --fit.

  usage: gnn_gru.py --test-ym M   ->  <run root>/base_runs/gnn_gru/fold_M/s1_all.parquet
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from ap7_features import (
    CAL_EXTRA_COLS,
    HIST_72H_COLS,
    NEW_GEOM_COLS,
    V2_WORK_ROOT,
    Timer,
    attach_incident_metadata,
    build_v2_targets_and_features,
    load_fold_dataset_v2,
)
from settings import epochs as _cap
from stage2_features import S1_PRED_COLS

RNG_SEED = 42

NN_FEAT_COLS_V2 = [
    "car", "ang_curv", "ang_pend_pos", "ang_pend_neg", "dcar_up", "dcar_dn", "dcurv_up",
    "v_ff_static", "cap_static",
    *NEW_GEOM_COLS,
    "doy_sin", "doy_cos", "hor_sin", "hor_cos", "dow_sin", "dow_cos",
    "is_weekend", "is_friday", "is_sunday", "is_peak_hour",
    "mob_esp", "mob_esp_lead24h", "mob_esp_lag24h", "mob_esp_x_sen",
    *CAL_EXTRA_COLS,
    "3d_fcst_temperature_2m", "3d_fcst_precipitation", "3d_fcst_cloud_cover",
    "3d_fcst_wind_speed_10m", "3d_fcst_wind_gusts_10m", "3d_fcst_rain_binary",
    "is_raining", "is_heavy_rain", "wind_gust_excess", "low_visibility_proxy",
    "rain_cum_3h", "rain_cum_6h", "wet_pavement_1h", "first_rain_after_dry",
    "precip_delta_1h", "sun_elev",
    *HIST_72H_COLS,
]

# 16 multi-task heads aligned in order:
#   0..9  : regression (10 heads)
#   10..14: binary breakdown probabilities (5 heads)
#   15    : quantile q10 speed (1 head)
NN_TARGETS_V2 = [
    # Regression (10)
    ("obs_speed",             "hat_speed",             "reg", "spd"),
    ("obs_vol",               "hat_vol",               "reg", "int"),
    ("obs_vol_per_lane",      "hat_vol_per_lane",      "reg", "int"),
    ("obs_hv_frac",           "hat_hv_frac",           "reg", "int"),
    ("obs_q_over_cap",        "hat_q_over_cap",        "reg", "int"),
    ("obs_speed_std4",        "hat_speed_std4",        "reg", "spd"),
    ("obs_shock_up",          "hat_shock_up",          "reg", "spd"),
    ("obs_shock_dn",          "hat_shock_dn",          "reg", "spd"),
    ("obs_speed_deficit_lim", "hat_speed_deficit_lim", "reg", "spd"),
    ("obs_spatial_drop_max",  "hat_spatial_drop_max",  "reg", "spd"),
    # Binary (5)
    ("obs_cong60",            "hat_p_cong60",          "bin", "spd"),
    ("obs_cong80",            "hat_p_cong80",          "bin", "spd"),
    ("obs_cong_rel",          "hat_p_cong_rel",        "bin", "spd"),
    ("obs_decel_shock",       "hat_p_decel",           "bin", "spd"),
    ("obs_queue_tail",        "hat_p_qtail",           "bin", "spd"),
    # Quantile q10 (1)
    ("obs_speed",             "hat_speed_q10",         "q10", "spd"),
]

N_REG = 10
N_BIN = 5
N_OUT = 16


# ---------------------------------------------------------------------------
# Stage 1: Upgraded Multi-Scale Directed Corridor GNN-GRU (Imputation-Masked)
# ---------------------------------------------------------------------------
class MaskedCorridorWindowDataset(Dataset):
    """Yields centered whole-corridor windows [t-half .. t+half] for one (t, sen) snapshot,
    flow-ordered upstream -> downstream, together with exact per-head imputation masks."""

    def __init__(
        self,
        X_grid: np.ndarray,   # (T, 2, P, C)
        Y_grid: np.ndarray,   # (T, 2, P, K)
        M_grid: np.ndarray,   # (T, 2, P, K) float32 1.0=valid non-imputed, 0.0=imputed
        indices: np.ndarray,  # (N, 2) of (t_idx, s_idx)
        day_lo_t: np.ndarray, # (T,) inclusive start t_idx of each timestamp's calendar day
        day_hi_t: np.ndarray, # (T,) inclusive end t_idx of each timestamp's calendar day
        half_win: int = 6,
    ) -> None:
        self.X = X_grid
        self.Y = Y_grid
        self.M = M_grid
        self.indices = indices
        self.day_lo_t = day_lo_t
        self.day_hi_t = day_hi_t
        self.half_win = half_win
        self.T = X_grid.shape[0]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        t, s = int(self.indices[idx, 0]), int(self.indices[idx, 1])
        # Strictly clamp window inside calendar day d so midnight d -> d+1 is NEVER crossed!
        t_seq = np.clip(
            np.arange(t - self.half_win, t + self.half_win + 1),
            int(self.day_lo_t[t]),
            int(self.day_hi_t[t]),
        )
        x_win = self.X[t_seq, s]
        y_tgt = self.Y[t, s]
        m_tgt = self.M[t, s]
        if s == 0:
            x_win = x_win[:, ::-1, :].copy()
            y_tgt = y_tgt[::-1, :].copy()
            m_tgt = m_tgt[::-1, :].copy()
        return torch.from_numpy(x_win), torch.from_numpy(y_tgt), torch.from_numpy(m_tgt), s


class MultiScaleDirectedCorridorGNNLayer(nn.Module):
    """Exact directed highway graph convolution across 1-hop, 2-hop, and 4-hop neighbors
    (up to +-8 km shockwave propagation at the exact same timestamp & carriageway direction!)."""

    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(dim, dim, kernel_size=3, padding=1, dilation=1)
        self.c2 = nn.Conv1d(dim, dim, kernel_size=3, padding=2, dilation=2)
        self.c4 = nn.Conv1d(dim, dim, kernel_size=3, padding=4, dilation=4)
        self.proj = nn.Linear(dim * 3, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        ht = h.transpose(1, 2)  # (B, D, P)
        m = torch.cat([F.gelu(self.c1(ht)), F.gelu(self.c2(ht)), F.gelu(self.c4(ht))], dim=1)
        m = self.drop(self.proj(m.transpose(1, 2)))
        return self.norm(h + m)


class MultiScaleCorridorGNNV2(nn.Module):
    def __init__(self, in_dim: int, n_pks: int = 100, d_model: int = 128, n_out: int = N_OUT) -> None:
        super().__init__()
        self.n_pks = n_pks
        self.loc_emb = nn.Embedding(2 * n_pks, 32)
        self.in_proj = nn.Linear(in_dim + 32, d_model)
        self.gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.t_norm = nn.LayerNorm(d_model)
        self.gnn1 = MultiScaleDirectedCorridorGNNLayer(d_model, dropout=0.15)
        self.gnn2 = MultiScaleDirectedCorridorGNNLayer(d_model, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_model, n_out),
        )
        self.register_buffer("pk_cre", torch.arange(n_pks, dtype=torch.long) + n_pks)
        self.register_buffer("pk_dec", torch.arange(n_pks - 1, -1, -1, dtype=torch.long))

    def forward(self, x_win: torch.Tensor, sen: torch.Tensor) -> torch.Tensor:
        B, W, P, C = x_win.shape
        loc_ids = torch.where(
            sen.unsqueeze(1) == 1,
            self.pk_cre.unsqueeze(0).expand(B, P),
            self.pk_dec.unsqueeze(0).expand(B, P),
        )
        le = self.loc_emb(loc_ids).unsqueeze(1).expand(B, W, P, -1)
        z = F.gelu(self.in_proj(torch.cat([x_win, le], dim=-1)))

        z_seq = z.permute(0, 2, 1, 3).reshape(B * P, W, -1)
        out_seq, _ = self.gru(z_seq)
        h_center = out_seq[:, W // 2, :].reshape(B, P, -1)
        h = self.t_norm(h_center + z[:, W // 2, :, :])

        h = self.gnn1(h)
        h = self.gnn2(h)
        return self.head(h)


def masked_multitask_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # 0..9: masked Huber regression
    m_reg = mask[..., :N_REG]
    l_reg_raw = F.smooth_l1_loss(pred[..., :N_REG], target[..., :N_REG], reduction="none")
    loss_reg = (l_reg_raw * m_reg).sum() / m_reg.sum().clamp_min(1.0)

    # 10..14: masked BCE with logits
    m_bin = mask[..., N_REG:N_REG + N_BIN]
    l_bin_raw = F.binary_cross_entropy_with_logits(
        pred[..., N_REG:N_REG + N_BIN], target[..., N_REG:N_REG + N_BIN], reduction="none"
    )
    loss_bin = (l_bin_raw * m_bin).sum() / m_bin.sum().clamp_min(1.0)

    # 15: masked Pinball q10
    m_q = mask[..., 15]
    err = target[..., 15] - pred[..., 15]
    l_q_raw = torch.maximum(0.10 * err, -0.90 * err)
    loss_q10 = (l_q_raw * m_q).sum() / m_q.sum().clamp_min(1.0)

    return loss_reg + 3.0 * loss_bin + 1.5 * loss_q10


def train_and_predict_neural_s1_v2(
    df: pd.DataFrame, grid_info: dict, out_dir: Path, timer: Timer, epochs: int = 18
) -> tuple[dict[str, np.ndarray], list[dict]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    timer.log(f"[GNN-GRU] Running on device={device} (amp={use_amp}, epochs={epochs})")
    torch.manual_seed(RNG_SEED)
    np.random.seed(RNG_SEED)

    T, P = grid_info["T"], grid_info["P"]
    ti, si, pi = grid_info["t_idx"], grid_info["s_idx"], grid_info["p_idx"]

    # Add binary hist_avail indicator (1 when lag7d is finite)
    df["hist_avail"] = np.isfinite(df["hist_lag7d_speed"].to_numpy()).astype(np.float32)
    feat_cols = NN_FEAT_COLS_V2 + ["hist_avail"]
    C = len(feat_cols)
    K = len(NN_TARGETS_V2)

    X_raw = np.full((T, 2, P, C), np.nan, dtype=np.float32)
    for ci, col in enumerate(feat_cols):
        X_raw[ti, si, pi, ci] = df[col].to_numpy(dtype=np.float32)

    Y_raw = np.zeros((T, 2, P, K), dtype=np.float32)
    M_raw = np.zeros((T, 2, P, K), dtype=np.float32)
    valid_spd = (df["speed_imputation"].to_numpy() == 0).astype(np.float32)
    valid_int = (df["intensity_imputation"].to_numpy() == 0).astype(np.float32)
    for ki, (tcol, _, _, mkind) in enumerate(NN_TARGETS_V2):
        Y_raw[ti, si, pi, ki] = df[tcol].to_numpy(dtype=np.float32)
        M_raw[ti, si, pi, ki] = valid_spd if mkind == "spd" else valid_int

    day_lo_t = grid_info["day_lo_t"]
    day_hi_t = grid_info["day_hi_t"]
    t_blk = np.full(T, -1, dtype=np.int8)
    t_blk[ti] = df["block_id"].to_numpy(dtype=np.int8)
    test_t = np.flatnonzero(t_blk < 0)
    train_t = np.flatnonzero(t_blk >= 0)

    oof_grid = np.zeros((T, 2, P, K), dtype=np.float32)
    test_grid_acc = np.zeros((len(test_t), 2, P, K), dtype=np.float32)
    test_pairs = np.array([(t, s) for t in test_t for s in (0, 1)], dtype=np.int32)

    model_dir = out_dir / "models" / "neural_stage1_v2"
    model_dir.mkdir(parents=True, exist_ok=True)

    for b in range(5):
        t_f0 = time.time()
        fit_t = train_t[t_blk[train_t] != b]
        val_t = train_t[t_blk[train_t] == b]

        # Strictly fold-train NaN-aware standardization (replaces missing early lags with 0.0 z-score!)
        x_sub = X_raw[fit_t[::6]]
        x_mu = np.nanmean(x_sub, axis=(0, 1, 2), keepdims=True).astype(np.float32)
        x_mu = np.nan_to_num(x_mu, nan=0.0)
        x_sd = np.nanstd(x_sub, axis=(0, 1, 2), keepdims=True).astype(np.float32)
        x_sd = np.maximum(np.nan_to_num(x_sd, nan=1.0), 1e-4)
        X_std = np.clip(np.nan_to_num((X_raw - x_mu) / x_sd, nan=0.0), -8.0, 8.0).astype(np.float32)

        y_mu = np.zeros((1, 1, 1, K), dtype=np.float32)
        y_sd = np.ones((1, 1, 1, K), dtype=np.float32)
        for ki, (_, _, kind, _) in enumerate(NN_TARGETS_V2):
            if kind in ("reg", "q10"):
                m_k = M_raw[fit_t[::6], :, :, ki] > 0.5
                vals = Y_raw[fit_t[::6], :, :, ki][m_k]
                if len(vals) > 100:
                    y_mu[0, 0, 0, ki] = float(vals.mean())
                    y_sd[0, 0, 0, ki] = max(float(vals.std()), 1e-3)
        Y_std = ((Y_raw - y_mu) / y_sd).astype(np.float32)

        # Stride=3 (15-min snapshots) in train for fast 14-epoch convergence; predict 100% of val & test!
        fit_pairs = np.array([(t, s) for t in fit_t[::3] for s in (0, 1)], dtype=np.int32)
        val_sub_pairs = np.array([(t, s) for t in val_t[::4] for s in (0, 1)], dtype=np.int32)
        val_all_pairs = np.array([(t, s) for t in val_t for s in (0, 1)], dtype=np.int32)

        dl_tr = DataLoader(MaskedCorridorWindowDataset(X_std, Y_std, M_raw, fit_pairs, day_lo_t, day_hi_t), batch_size=192, shuffle=True, num_workers=2, pin_memory=True)
        dl_va = DataLoader(MaskedCorridorWindowDataset(X_std, Y_std, M_raw, val_sub_pairs, day_lo_t, day_hi_t), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

        model = MultiScaleCorridorGNNV2(in_dim=C, n_pks=P, d_model=128, n_out=K).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        best_val = 1e9
        best_state = None
        for ep in range(epochs):
            model.train()
            for xb, yb, mb, sb in dl_tr:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                sb = sb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    pred = model(xb, sb)
                    loss = masked_multitask_loss(pred, yb, mb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if scaler.is_enabled() or torch.isfinite(gn):  # off without CUDA: skip a non-finite step as the scaler does on the GPU
                    scaler.step(opt)
                scaler.update()
            sched.step()

            model.eval()
            vloss, vn = 0.0, 0
            with torch.no_grad():
                for xb, yb, mb, sb in dl_va:
                    xb, yb, mb, sb = xb.to(device), yb.to(device), mb.to(device), sb.to(device)
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        vloss += float(masked_multitask_loss(model(xb, sb), yb, mb).item()) * len(xb)
                    vn += len(xb)
            vloss /= max(vn, 1)
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        torch.save(best_state, model_dir / f"corridor_gnn_v2_fold{b}.pt")
        model.eval()

        def predict_pairs(pairs: np.ndarray) -> np.ndarray:
            dl = DataLoader(MaskedCorridorWindowDataset(X_std, Y_std, M_raw, pairs, day_lo_t, day_hi_t), batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
            preds = []
            with torch.no_grad():
                for xb, _, _, sb in dl:
                    xb, sb = xb.to(device), sb.to(device)
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        out = model(xb, sb)
                    out = out.float().cpu().numpy()
                    out[..., N_REG:N_REG + N_BIN] = 1.0 / (1.0 + np.exp(-np.clip(out[..., N_REG:N_REG + N_BIN], -15.0, 15.0)))
                    out = out * y_sd[0, 0] + y_mu[0, 0]
                    s_np = sb.cpu().numpy()
                    for i in range(len(s_np)):
                        if s_np[i] == 0:
                            out[i] = out[i, ::-1, :]
                    preds.append(out)
            return np.concatenate(preds, axis=0)

        p_val = predict_pairs(val_all_pairs)
        for idx_p, (t, s) in enumerate(val_all_pairs):
            oof_grid[t, s] = p_val[idx_p]

        p_te = predict_pairs(test_pairs)
        t_to_pos = {int(t): idx_t for idx_t, t in enumerate(test_t)}
        for idx_p, (t, s) in enumerate(test_pairs):
            test_grid_acc[t_to_pos[int(t)], s] += p_te[idx_p] / 5.0

        timer.log(f"  [GNN-GRU] fold {b} done: best_val={best_val:.4f} [{time.time() - t_f0:.1f}s]")
        del X_std, Y_std, model, opt, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for idx_t, t in enumerate(test_t):
        oof_grid[t] = test_grid_acc[idx_t]

    test_mask = df["is_test"].to_numpy() == 1
    nn_preds: dict[str, np.ndarray] = {}
    s1_rows = []
    for ki, (tcol, pred_col, kind, mkind) in enumerate(NN_TARGETS_V2):
        arr = oof_grid[ti, si, pi, ki].astype(np.float32)
        if kind == "bin":
            arr = np.clip(arr, 1e-6, 1.0 - 1e-6)
        nn_preds[pred_col] = arr
        y_te = df.loc[test_mask, tcol].to_numpy(dtype=np.float32)
        c_te = (valid_spd[test_mask] > 0.5) if mkind == "spd" else (valid_int[test_mask] > 0.5)
        p_te = arr[test_mask]
        rec = dict(stage1_tag="Neural_CorridorGNN_v2", target=tcol, pred=pred_col, objective=kind)
        if kind == "bin":
            rec["test_auroc"] = round(float(roc_auc_score(y_te, p_te)), 4) if y_te.sum() > 0 else 0.5
            rec["test_auprc"] = round(float(average_precision_score(y_te, p_te)), 4) if y_te.sum() > 0 else 0.0
            rec["test_prev"] = round(float(y_te.mean()), 4)
            if c_te.sum() > 100 and y_te[c_te].sum() > 0:
                rec["clean_auroc"] = round(float(roc_auc_score(y_te[c_te], p_te[c_te])), 4)
                rec["clean_auprc"] = round(float(average_precision_score(y_te[c_te], p_te[c_te])), 4)
            timer.log(f"  [NN-S1] {pred_col:<21s} (bin) | AUROC={rec['test_auroc']:.4f} AUPRC={rec['test_auprc']:.4f} cleanAP={rec.get('clean_auprc',0):.4f}")
        elif kind == "q10":
            cov = float((y_te <= p_te).mean())
            pin = float(np.mean(np.maximum(0.10 * (y_te - p_te), -0.90 * (y_te - p_te))))
            rec["test_coverage"] = round(cov, 4)
            rec["test_pinball"] = round(pin, 4)
            timer.log(f"  [NN-S1] {pred_col:<21s} (q10) | cov={cov:.4f} pinball={pin:.3f}")
        else:
            rec["test_r2"] = round(float(r2_score(y_te, p_te)), 4)
            rec["test_rmse"] = round(float(np.sqrt(np.mean((y_te - p_te) ** 2))), 4)
            if c_te.sum() > 100:
                rec["clean_r2"] = round(float(r2_score(y_te[c_te], p_te[c_te])), 4)
                rec["clean_rmse"] = round(float(np.sqrt(np.mean((y_te[c_te] - p_te[c_te]) ** 2))), 4)
            timer.log(f"  [NN-S1] {pred_col:<21s} (reg) | R2={rec['test_r2']:.4f} RMSE={rec['test_rmse']:.3f} cleanR2={rec.get('clean_r2',0):.4f}")
        s1_rows.append(rec)

    del X_raw, Y_raw, M_raw, oof_grid, test_grid_acc
    gc.collect()
    return nn_preds, s1_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-ym", type=int, required=True)
    parser.add_argument("--smoke", action="store_true", help="1 epoch")
    args = parser.parse_args()

    timer = Timer()
    out_dir = V2_WORK_ROOT / "gnn_gru" / f"fold_{args.test_ym}"
    out_dir.mkdir(parents=True, exist_ok=True)

    df, test_start, test_end = load_fold_dataset_v2(args.test_ym, timer)
    df, grid_info = build_v2_targets_and_features(df, timer)
    df, inc = attach_incident_metadata(df, test_end, timer)      # same rows and order as every Stage-2 input

    nn_preds, nn_s1_metrics = train_and_predict_neural_s1_v2(df, grid_info, out_dir, timer, epochs=1 if args.smoke else _cap(14))
    out = df[["dat", "sen", "pk", "block_id", "is_test"]].copy()
    for c in S1_PRED_COLS:
        out[c] = nn_preds[c]
    out.to_parquet(out_dir / "s1_all.parquet", index=False)      # training rows out-of-fold, test rows the mean of the 5 block models
    from stage1 import stage1_metrics                            # the test-month metrics in the format of stage1.py
    with open(out_dir / "done.json", "w") as f:
        json.dump(dict(test_ym=args.test_ym, stage1=stage1_metrics(df, nn_preds, df["is_test"].to_numpy() == 1), stage1_log=nn_s1_metrics), f, indent=2, default=float)
    timer.log(f"[GNN-GRU] Fold {args.test_ym} finished -> {out_dir}")


if __name__ == "__main__":
    main()
