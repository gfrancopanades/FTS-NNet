#!/usr/bin/env python3
"""Data loading, incident reconstruction, crash-rate (empirical-Bayes) features and evaluation helpers.

Reads the assembled 5-min input with the ±15-min crash label (src/data/make_labels.py) from settings.DATA_DIR.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from settings import DATA_DIR, DATA_FILE

CSV_PATH = DATA_DIR / DATA_FILE
STAMPS_PATH = DATA_DIR / "crash_stamps_raw.parquet"

TRAIN_START = "2024-04-04"
ALL_TEST_YMS = [202505, 202506, 202507, 202508, 202509]

# Month boundaries (inclusive start, exclusive end) for rolling-origin folds
FOLD_DATES: dict[int, tuple[str, str]] = {
    202505: ("2025-05-01", "2025-06-01"),
    202506: ("2025-06-01", "2025-07-01"),
    202507: ("2025-07-01", "2025-08-01"),
    202508: ("2025-08-01", "2025-09-01"),
    202509: ("2025-09-01", "2025-10-01"),
}


class Timer:
    def __init__(self) -> None:
        self.t0 = time.time()

    def log(self, msg: str) -> None:
        print(f"[{time.time() - self.t0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Incident reconstruction (exact match to event_level_metrics.py & Diag 1/2/3)
# ---------------------------------------------------------------------------
def load_raw_stamps(start: str, end: str) -> pd.DataFrame:
    s = pd.read_parquet(STAMPS_PATH)
    s["dat"] = pd.to_datetime(s["dat"])
    if s["sen"].dtype == object:
        s["sen"] = s["sen"].map({"dec": 0, "cre": 1}).fillna(1).astype(np.int8)
    else:
        s["sen"] = s["sen"].astype(np.int8)
    s = s[(s["dat"] >= start) & (s["dat"] < end)].copy()
    return (
        s.drop_duplicates(["sen", "pk", "dat"])
        .sort_values(["dat", "sen", "pk"])
        .reset_index(drop=True)
    )


def build_incidents(
    stamps: pd.DataFrame, merge_hours: float = 2.0, pk_tol: int = 2
) -> pd.DataFrame:
    ev = (
        stamps.groupby(["sen", "dat"])
        .agg(
            pkmin=("pk", "min"),
            pkmax=("pk", "max"),
            level=("C_NIVELL_AFECTACIO", "max"),
            length=("F_LONG_AFECTACIO", "max"),
            duration=("F_TEMPS_AFECTACIO", "max"),
        )
        .reset_index()
        .sort_values(["dat", "sen"])
    )
    gap = pd.Timedelta(hours=merge_hours)
    open_, done = [], []
    for r in ev.itertuples(index=False):
        still = []
        for inc in open_:
            (still if r.dat - inc["tmax"] <= gap else done).append(inc)
        open_ = still
        hits = [
            inc
            for inc in open_
            if inc["sen"] == r.sen
            and not (r.pkmax < inc["pkmin"] - pk_tol or r.pkmin > inc["pkmax"] + pk_tol)
        ]
        if not hits:
            open_.append(
                dict(
                    sen=int(r.sen),
                    tmin=r.dat,
                    tmax=r.dat,
                    pkmin=int(r.pkmin),
                    pkmax=int(r.pkmax),
                    pk0_min=int(r.pkmin),
                    pk0_max=int(r.pkmax),
                    n_stamps=1,
                    level=float(r.level) if pd.notna(r.level) else np.nan,
                    length=float(r.length) if pd.notna(r.length) else np.nan,
                    duration=float(r.duration) if pd.notna(r.duration) else np.nan,
                )
            )
            continue
        inc = hits[0]
        for other in hits[1:]:
            if other["tmin"] < inc["tmin"]:
                inc["tmin"] = other["tmin"]
                inc["pk0_min"] = other["pk0_min"]
                inc["pk0_max"] = other["pk0_max"]
            inc["pkmin"] = min(inc["pkmin"], other["pkmin"])
            inc["pkmax"] = max(inc["pkmax"], other["pkmax"])
            inc["n_stamps"] += other["n_stamps"]
            for k in ("level", "length", "duration"):
                inc[k] = float(np.nanmax([inc[k], other[k]]))
            open_.remove(other)
        inc["tmax"] = r.dat
        inc["pkmin"] = min(inc["pkmin"], int(r.pkmin))
        inc["pkmax"] = max(inc["pkmax"], int(r.pkmax))
        inc["n_stamps"] += 1
        for k in ("level", "length", "duration"):
            val = float(getattr(r, k)) if pd.notna(getattr(r, k)) else np.nan
            inc[k] = float(np.nanmax([inc[k], val]))
    inc_df = pd.DataFrame(done + open_).sort_values(["tmin", "sen"]).reset_index(drop=True)
    inc_df["incident_id"] = np.arange(len(inc_df), dtype=np.int32)
    return inc_df


# ---------------------------------------------------------------------------
# Solar elevation & directional glare (AP-7 BCN: 41.55N, 2.15E)
# ---------------------------------------------------------------------------
def compute_solar_features(
    dat_ns: np.ndarray, sen: np.ndarray, cloud: np.ndarray
) -> dict[str, np.ndarray]:
    ts = pd.to_datetime(dat_ns)
    doy = ts.dayofyear.to_numpy(dtype=np.float32)
    is_dst = ((doy >= 87) & (doy <= 301)).astype(np.float32)
    utc_hour = (
        ts.hour.to_numpy(dtype=np.float32)
        + ts.minute.to_numpy(dtype=np.float32) / 60.0
        - (1.0 + is_dst)
    )
    lat = math.radians(41.55)
    lon_deg = 2.15
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (utc_hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    time_offset = eqtime + 4.0 * lon_deg
    tst = utc_hour * 60.0 + time_offset
    ha = np.deg2rad((tst / 4.0) - 180.0)
    sin_alt = np.clip(
        np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha), -1.0, 1.0
    )
    elev_rad = np.arcsin(sin_alt)
    elev_deg = np.rad2deg(elev_rad).astype(np.float32)

    cos_az = np.clip(
        (np.sin(decl) - np.sin(lat) * sin_alt) / np.maximum(np.cos(lat) * np.cos(elev_rad), 1e-6),
        -1.0,
        1.0,
    )
    az_deg = np.rad2deg(np.arccos(cos_az))
    az_deg = np.where(ha > 0.0, 360.0 - az_deg, az_deg).astype(np.float32)

    # PK 120 (Girona) -> PK 220 (Tarragona): cre (1) ~ 240 deg (SW), dec (0) ~ 60 deg (NE)
    bearing = np.where(sen == 1, 240.0, 60.0).astype(np.float32)
    align = np.maximum(0.0, np.cos(np.deg2rad(az_deg - bearing)))
    low_sun = ((elev_deg > 0.0) & (elev_deg < 25.0)).astype(np.float32) * np.exp(
        -0.5 * ((elev_deg - 10.0) / 8.0) ** 2
    )
    clear = np.clip(1.0 - cloud / 100.0, 0.0, 1.0).astype(np.float32)
    return {
        "sun_elev": elev_deg,
        "sun_az": az_deg,
        "is_dark": (elev_deg < -6.0).astype(np.float32),
        "is_twilight": ((elev_deg >= -6.0) & (elev_deg <= 6.0)).astype(np.float32),
        "sun_glare": (align * low_sun * clear).astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Incident metadata attachment (onset target, incident_id, cluster weights)
# ---------------------------------------------------------------------------
def attach_incident_metadata(
    df: pd.DataFrame, test_end: str, timer: Timer
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stamps = load_raw_stamps(TRAIN_START, test_end)
    inc = build_incidents(stamps, merge_hours=2.0, pk_tol=2)
    timer.log(f"Reconstructed {len(inc):,} incidents across [{TRAIN_START}, {test_end})")

    pos_idx = np.flatnonzero(df["ACCIDENT"].to_numpy() == 1)
    pos_sen = df["sen"].to_numpy()[pos_idx]
    pos_pk = df["pk"].to_numpy()[pos_idx]
    pos_t = df["dat"].to_numpy()[pos_idx].astype("datetime64[m]").astype(np.int64)

    iid_pos = np.full(len(pos_idx), -1, dtype=np.int32)
    onset_pos = np.zeros(len(pos_idx), dtype=np.int8)

    for r in inc.itertuples(index=False):
        t0 = np.datetime64(r.tmin, "m").astype(np.int64)
        t1 = np.datetime64(r.tmax, "m").astype(np.int64)
        m = (
            (pos_sen == r.sen)
            & (pos_pk >= r.pkmin - 2)
            & (pos_pk <= r.pkmax + 2)
            & (pos_t >= t0 - 15)
            & (pos_t <= t1 + 15)
            & (iid_pos < 0)
        )
        iid_pos[m] = r.incident_id
        m_on = (
            m
            & (pos_pk >= r.pk0_min - 1)
            & (pos_pk <= r.pk0_max + 1)
            & (pos_t >= t0 - 15)
            & (pos_t <= t0 + 15)
        )
        onset_pos[m_on] = 1

    # Incident cluster size -> inverse sqrt weights (computed separately per split?
    # Note: inc_cluster_w is ONLY used as training sample weight on training rows!)
    inc_sizes = pd.Series(iid_pos).value_counts().to_dict()
    w_pos = np.array(
        [1.0 / math.sqrt(max(inc_sizes.get(int(i), 1), 1)) for i in iid_pos],
        dtype=np.float32,
    )
    w_pos = w_pos / np.maximum(w_pos.mean(), 1e-6)

    inc_w = np.ones(len(df), dtype=np.float32)
    inc_w[pos_idx] = w_pos
    y_onset = np.zeros(len(df), dtype=np.int8)
    y_onset[pos_idx] = onset_pos
    row_iid = np.full(len(df), -1, dtype=np.int32)
    row_iid[pos_idx] = iid_pos

    df["inc_cluster_w"] = inc_w
    df["y_onset"] = y_onset
    df["incident_id"] = row_iid

    # Attach exact positive cell count to inc table
    inc["n_pos_cells"] = inc["incident_id"].map(inc_sizes).fillna(0).astype(np.int32)
    inc["disruption_kmh"] = (
        inc["length"].fillna(0.0) * inc["duration"].fillna(0.0)
    ).astype(np.float32)
    inc["ym"] = (inc["tmin"].dt.year * 100 + inc["tmin"].dt.month).astype(np.int32)

    timer.log(
        f"Matched {(iid_pos >= 0).sum():,}/{len(pos_idx):,} positives | "
        f"onset-only={int(y_onset.sum()):,} ({y_onset.sum()/max(len(pos_idx),1)*100:.1f}%)"
    )
    return df, inc


# ---------------------------------------------------------------------------
# Strictly OOF Directional + Spatially Smoothed Hierarchical EB Priors
# ---------------------------------------------------------------------------
def compute_eb_priors_from_slice(
    fit_df: pd.DataFrame, target_df: pd.DataFrame, target_col: str = "ACCIDENT"
) -> dict[str, np.ndarray]:
    p0 = float(fit_df[target_col].mean())
    unique_pks = np.sort(target_df["pk"].unique())
    P = len(unique_pks)

    g_sp = fit_df.groupby(["sen", "pk"], sort=False)[target_col].agg(["sum", "count"])
    sum_mat = np.zeros((2, P), dtype=np.float64)
    cnt_mat = np.zeros((2, P), dtype=np.float64)
    for (s, pk_val), row in g_sp.iterrows():
        pi = int(np.searchsorted(unique_pks, pk_val))
        if pi < P and unique_pks[pi] == pk_val:
            sum_mat[int(s), pi] = row["sum"]
            cnt_mat[int(s), pi] = row["count"]

    eb_sp = (sum_mat + 5000.0 * p0) / (cnt_mat + 5000.0)

    offsets = np.arange(-3, 4)
    kern = np.exp(-0.5 * (offsets / 1.5) ** 2)
    kern /= kern.sum()
    ksum = np.zeros_like(sum_mat)
    kcnt = np.zeros_like(cnt_mat)
    for pi in range(P):
        for off, kw in zip(offsets, kern):
            pj = pi + off
            if 0 <= pj < P:
                ksum[:, pi] += kw * sum_mat[:, pj]
                kcnt[:, pi] += kw * cnt_mat[:, pj]
    eb_sp_kern = (ksum + 3000.0 * p0) / (kcnt + 3000.0)

    s_t = target_df["sen"].to_numpy(dtype=np.int32)
    p_t = np.searchsorted(unique_pks, target_df["pk"].to_numpy())
    r_sp = eb_sp[s_t, p_t].astype(np.float32)
    r_sp_kern = eb_sp_kern[s_t, p_t].astype(np.float32)

    g_hb = fit_df.groupby(["sen", "pk", "hor_band", "daytype"], sort=False)[target_col].agg(
        ["sum", "count"]
    )
    idx_hb = pd.MultiIndex.from_arrays([
        target_df["sen"].to_numpy(),
        target_df["pk"].to_numpy(),
        target_df["hor_band"].to_numpy(),
        target_df["daytype"].to_numpy(),
    ])
    m_hb = g_hb.reindex(idx_hb)
    r_hb = (
        (m_hb["sum"].fillna(0.0).to_numpy(dtype=np.float64) + 1500.0 * r_sp_kern)
        / (m_hb["count"].fillna(0.0).to_numpy(dtype=np.float64) + 1500.0)
    ).astype(np.float32)

    g_fine = fit_df.groupby(["sen", "pk", "hor", "daytype"], sort=False)[target_col].agg(
        ["sum", "count"]
    )
    idx_fine = pd.MultiIndex.from_arrays([
        target_df["sen"].to_numpy(),
        target_df["pk"].to_numpy(),
        target_df["hor"].to_numpy(),
        target_df["daytype"].to_numpy(),
    ])
    m_fine = g_fine.reindex(idx_fine)
    r_fine = (
        (m_fine["sum"].fillna(0.0).to_numpy(dtype=np.float64) + 400.0 * r_hb)
        / (m_fine["count"].fillna(0.0).to_numpy(dtype=np.float64) + 400.0)
    ).astype(np.float32)

    g_rn = fit_df.groupby(["sen", "pk", "hor_band", "is_raining"], sort=False)[target_col].agg(
        ["sum", "count"]
    )
    idx_rn = pd.MultiIndex.from_arrays([
        target_df["sen"].to_numpy(),
        target_df["pk"].to_numpy(),
        target_df["hor_band"].to_numpy(),
        target_df["is_raining"].to_numpy(),
    ])
    m_rn = g_rn.reindex(idx_rn)
    r_rain = (
        (m_rn["sum"].fillna(0.0).to_numpy(dtype=np.float64) + 600.0 * r_hb)
        / (m_rn["count"].fillna(0.0).to_numpy(dtype=np.float64) + 600.0)
    ).astype(np.float32)

    return {
        "eb_sen_pk": r_sp,
        "eb_sen_pk_kern": r_sp_kern,
        "eb_sen_pk_hb_dt": r_hb,
        "eb_sen_pk_hor_dt": r_fine,
        "eb_sen_pk_hb_rain": r_rain,
    }


def add_oof_eb_priors(
    df: pd.DataFrame, timer: Timer, target_col: str = "ACCIDENT", prefix: str = ""
) -> pd.DataFrame:
    timer.log(f"Computing strictly OOF directional EB priors (5 blocks, target={target_col})...")
    base_cols = [
        "eb_sen_pk",
        "eb_sen_pk_kern",
        "eb_sen_pk_hb_dt",
        "eb_sen_pk_hor_dt",
        "eb_sen_pk_hb_rain",
    ]
    out_cols = [f"{prefix}{c}" for c in base_cols]
    for c in out_cols:
        df[c] = np.zeros(len(df), dtype=np.float32)

    need = ["sen", "pk", "hor", "hor_band", "daytype", "is_raining", target_col]
    blk = df["block_id"].to_numpy()
    for b in range(5):
        val_m = blk == b
        fit_m = (blk >= 0) & (blk != b)
        res = compute_eb_priors_from_slice(df.loc[fit_m, need], df.loc[val_m, need], target_col)
        for bc, oc in zip(base_cols, out_cols):
            df.loc[val_m, oc] = res[bc]

    test_m = blk < 0
    fit_all = blk >= 0
    res_te = compute_eb_priors_from_slice(df.loc[fit_all, need], df.loc[test_m, need], target_col)
    for bc, oc in zip(base_cols, out_cols):
        df.loc[test_m, oc] = res_te[bc]
    return df


