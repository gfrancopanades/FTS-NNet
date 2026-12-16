#!/usr/bin/env python3
"""Feature engineering shared by Stage 1 and Stage 2.

Reads the merged 5-min corridor table (ap7_data.CSV_PATH) and adds:
  1. Static directional road-design & entrance/exit geometry (`static_road_geometry.parquet`,
     built by src/data/build_static_road_geometry.py from pre-study rows only).
  2. Imputation masks (`valid_spd`, `valid_int`) used STRICTLY to mask Stage-1 training targets
     and historical traffic averages (NEVER passed as model features!).
  3. Three physical freeway crash-mechanism Stage-1 targets:
       - `obs_queue_tail`        : high speed self (>80) hitting slow downstream (<65, drop >20)
       - `obs_speed_deficit_lim` : max(0, geo_maxspeed_kmh - mean_speed)
       - `obs_spatial_drop_max`  : max(0, mean_speed - min(speed_dn1, speed_dn2))
  4. Strictly 72-h-admissible historical traffic state under daily `d-3 00:00` batch issuance
     (every input for target day `d` is frozen >= 72 h before day `d` begins at `d 00:00`):
       - `hist_lag7d_*`  (t - 168h, smoothed +-10min, imputed rows masked)
       - `hist_lag14d_*` (t - 336h, smoothed +-10min, imputed rows masked)
       - `hist_t28d_*`   (strictly causal trailing [d-31 .. d-4] day-regime mean ending d-4 23:55)
       - `hist_corridor_vol_trend` (trailing [d-11..d-4] / [d-39..d-12] corridor demand ratio)
  5. Deterministic Catalan/Spanish holiday lead/lag & AP-7 truck-ban calendar.
"""
from __future__ import annotations

import gc
import time

import duckdb
import numpy as np
import pandas as pd

from settings import BASE, DATA_DIR, RUN_ROOT  # noqa: E402
from ap7_data import (  # noqa: E402,F401  (add_oof_eb_priors, attach_incident_metadata: re-exported)
    CSV_PATH,
    FOLD_DATES,
    TRAIN_START,
    Timer,
    add_oof_eb_priors,
    attach_incident_metadata,
    compute_solar_features,
)

# Run folders (see settings.py; override with AP7_RUN_ROOT / AP7_DATA_DIR)
RUN_BASE_ROOT = RUN_ROOT
V2_WORK_ROOT = BASE
STATIC_GEOM_PATH = DATA_DIR / "static_road_geometry.parquet"

# Official Catalan / Spanish public holidays in 2024-2025 (deterministic, known years ahead)
CAT_HOLIDAYS_2024_2025 = {
    # 2024
    20240101, 20240106, 20240329, 20240401, 20240501, 20240520,
    20240624, 20240815, 20240911, 20240924, 20241012, 20241101,
    20241206, 20241208, 20241225, 20241226,
    # 2025
    20250101, 20250106, 20250418, 20250421, 20250501, 20250609,
    20250624, 20250815, 20250911, 20250924, 20251012, 20251101,
    20251206, 20251208, 20251225, 20251226,
}

NEW_GEOM_COLS = [
    "geo_lanes", "geo_slope_pct", "geo_curvature_1perm", "geo_radius_m",
    "geo_maxspeed_kmh", "elevation_m", "up5_lanes_min", "up5_slope_mean",
    "up5_curvature_max", "dist_up_junc_km", "dist_dn_junc_km", "min_junc_dist_km",
    "junc_prox_inv", "n_junc_in_1km", "n_junc_within_2km", "junc_spacing_km",
    "is_weave_zone", "maxspeed_drop_up", "maxspeed_drop_dn", "lane_drop_dn1",
    "elev_grad_up", "elev_grad_dn", "lane_drop_up5", "inv_radius",
]

CAL_EXTRA_COLS = [
    "is_holiday", "is_day_before_holiday", "is_day_after_holiday",
    "is_bridge_day", "is_summer_peak", "is_truck_ban_window",
]

HIST_72H_COLS = [
    "hist_lag7d_speed", "hist_lag7d_vol", "hist_lag7d_cong60", "hist_lag7d_std4",
    "hist_lag14d_speed", "hist_lag14d_vol", "hist_lag14d_cong60",
    "hist_t28d_speed", "hist_t28d_vol", "hist_t28d_hv_frac",
    "hist_t28d_cong60", "hist_t28d_std4", "hist_t28d_decel", "hist_t28d_qtail",
    "hist_corridor_vol_trend",
]


def load_fold_dataset_v2(test_ym: int, timer: Timer) -> tuple[pd.DataFrame, str, str]:
    """Load the rows of one test month (training from TRAIN_START to its start, then the test month) from the merged CSV,
    plus `speed_imputation` & `intensity_imputation` (STRICTLY for Stage-1 target masking)."""
    test_start, test_end = FOLD_DATES[test_ym]
    timer.log(f"Loading CSV via DuckDB for fold {test_ym} ([{TRAIN_START}, {test_end}))...")
    cols = [
        "dat", "pk", "sen", "anyo", "mes", "dia", "diaSem", "hor", "5min",
        "3d_fcst_temperature_2m", "3d_fcst_precipitation", "3d_fcst_snowfall",
        "3d_fcst_cloud_cover", "3d_fcst_wind_speed_10m", "3d_fcst_wind_gusts_10m",
        "3d_fcst_rain_binary",
        "mean_speed", "speed_imputation", "car", "intensity_imputation",
        "intTot", "intP", "ACCIDENT",
        "mob_esp", "ang_curv", "ang_pend_pos", "ang_pend_neg", "segment",
    ]
    sel = ", ".join(f'"{c}"' for c in cols)
    q = f"""
        SELECT {sel}
        FROM read_csv('{CSV_PATH}', delim=';', header=true, ignore_errors=true)
        WHERE pk >= 120 AND pk <= 220
          AND CAST(dat AS TIMESTAMP) >= TIMESTAMP '{TRAIN_START} 00:00:00'
          AND CAST(dat AS TIMESTAMP) <  TIMESTAMP '{test_end} 00:00:00'
    """
    df = duckdb.query(q).df()
    df["dat"] = pd.to_datetime(df["dat"])
    if df["sen"].dtype == object:
        df["sen"] = df["sen"].map({"dec": 0, "cre": 1}).fillna(1).astype(np.int8)
    else:
        df["sen"] = df["sen"].astype(np.int8)

    for c in ("pk", "anyo", "mes", "dia", "diaSem", "hor", "5min", "segment"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int16)
    for c in ("ACCIDENT", "speed_imputation", "intensity_imputation"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int8)

    float_cols = [
        "3d_fcst_temperature_2m", "3d_fcst_precipitation", "3d_fcst_snowfall",
        "3d_fcst_cloud_cover", "3d_fcst_wind_speed_10m", "3d_fcst_wind_gusts_10m",
        "3d_fcst_rain_binary", "mean_speed", "car", "intTot", "intP",
        "mob_esp", "ang_curv", "ang_pend_pos", "ang_pend_neg",
    ]
    for c in float_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)

    # one row per direction, kilometre and 5-min interval (duplicates collapsed, a crash-affected row kept first);
    # sorted by direction, kilometre and time
    df.sort_values(
        ["sen", "pk", "dat", "ACCIDENT", "intTot"],
        ascending=[True, True, True, False, False],
        inplace=True,
    )
    df.drop_duplicates(["sen", "pk", "dat"], keep="first", inplace=True)
    df.sort_values(["sen", "pk", "dat"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["ym"] = (df["anyo"].astype(np.int32) * 100 + df["mes"].astype(np.int32)).astype(np.int32)
    df["day_int"] = (df["ym"] * 100 + df["dia"].astype(np.int32)).astype(np.int32)
    df["loc_id"] = (df["sen"].astype(np.int16) * 200 + (df["pk"] - 120)).astype(np.int16)
    df["is_test"] = (df["dat"].to_numpy() >= np.datetime64(test_start)).astype(np.int8)

    # Identical 5 contiguous chronological CV blocks strictly within training (< test_start)
    tr_days = np.sort(df.loc[df["is_test"] == 0, "day_int"].unique())
    day_to_blk = {int(d): min(4, int(i * 5 // len(tr_days))) for i, d in enumerate(tr_days)}
    blk = df["day_int"].map(day_to_blk).fillna(-1).to_numpy(dtype=np.int8)
    blk[df["is_test"].to_numpy() == 1] = -1
    df["block_id"] = blk

    # Merge the static road geometry of the directional kilometres (src/data/build_static_road_geometry.py: rows before 2024-04-04 only)
    geom = pd.read_parquet(STATIC_GEOM_PATH)
    df = df.merge(geom, on=["sen", "pk"], how="left")
    for c in NEW_GEOM_COLS:
        assert df[c].notna().all(), f"NaN found after geometry merge in {c}!"

    n_tr = int((df["is_test"] == 0).sum())
    n_te = int((df["is_test"] == 1).sum())
    spd_imp_tr = 100.0 * float(df.loc[df["is_test"] == 0, "speed_imputation"].mean())
    spd_imp_te = 100.0 * float(df.loc[df["is_test"] == 1, "speed_imputation"].mean())
    timer.log(
        f"Loaded fold {test_ym}: total={len(df):,} | train={n_tr:,} (spd_imp={spd_imp_tr:.1f}%) "
        f"| test={n_te:,} (pos={int(df.loc[df['is_test']==1, 'ACCIDENT'].sum()):,}, spd_imp={spd_imp_te:.1f}%)"
    )
    return df, test_start, test_end


def build_v2_targets_and_features(
    df: pd.DataFrame, timer: Timer
) -> tuple[pd.DataFrame, dict]:
    """Build the Stage-1 targets and the 72-h-admissible covariates on the (T, 2, P) grid, including:
      - 3 physical crash-mechanism targets (obs_queue_tail, obs_speed_deficit_lim, obs_spatial_drop_max)
      - Deterministic Catalan/Spanish holiday & truck-ban calendar
      - Strictly 72-h-admissible historical traffic state (lag7d, lag14d, trailing 28 days ending d-4)
      - Imputation-clean static free-flow & capacity estimates (train-only)
    """
    timer.log("Building dense targets, static geometry, calendar & >=72h traffic history on (T, 2, P) grid...")
    unique_t = np.sort(df["dat"].unique())
    unique_pks = np.sort(df["pk"].unique())
    T, P = len(unique_t), len(unique_pks)
    t_idx = np.searchsorted(unique_t, df["dat"].to_numpy())
    p_idx = np.searchsorted(unique_pks, df["pk"].to_numpy())
    s_idx = df["sen"].to_numpy(dtype=np.int32)

    dt_sec = np.diff(unique_t).astype("timedelta64[s]").astype(np.int64)
    step_ok = np.concatenate([[False], dt_sec == 300])

    def to_grid(vals: np.ndarray, fill=np.nan) -> np.ndarray:
        g = np.full((T, 2, P), fill, dtype=np.float32)
        g[t_idx, s_idx, p_idx] = vals.astype(np.float32)
        return g

    def from_grid(g: np.ndarray) -> np.ndarray:
        return g[t_idx, s_idx, p_idx]

    def shift_dir(g: np.ndarray, step: int) -> np.ndarray:
        """step > 0 = downstream, step < 0 = upstream (cre s=1: +pk; dec s=0: -pk)."""
        out = g.copy()
        if step > 0:
            out[:, 1, :-step] = g[:, 1, step:]
            out[:, 1, -step:] = g[:, 1, -1:]
            out[:, 0, step:] = g[:, 0, :-step]
            out[:, 0, :step] = g[:, 0, :1]
        elif step < 0:
            k = -step
            out[:, 1, k:] = g[:, 1, :-k]
            out[:, 1, :k] = g[:, 1, :1]
            out[:, 0, :-k] = g[:, 0, k:]
            out[:, 0, -k:] = g[:, 0, -1:]
        return out

    # 1. Strictly pre-cutoff static free-flow speed & capacity (computed on NON-IMPUTED train rows!)
    train_mask = df["is_test"].to_numpy() == 0
    valid_spd = df["speed_imputation"].to_numpy() == 0
    valid_int = df["intensity_imputation"].to_numpy() == 0

    car_g = np.zeros((2, P), dtype=np.float32)
    curv_g = np.zeros((2, P), dtype=np.float32)
    vff_g = np.full((2, P), 100.0, dtype=np.float32)
    cap_g = np.full((2, P), 200.0, dtype=np.float32)

    df_tr = df.loc[train_mask, ["sen", "pk", "car", "ang_curv", "mean_speed", "intTot", "speed_imputation", "intensity_imputation"]]
    for (s, pk_val), grp in df_tr.groupby(["sen", "pk"], sort=False):
        pi = int(np.searchsorted(unique_pks, pk_val))
        car_g[s, pi] = float(grp["car"].iloc[0])
        curv_g[s, pi] = float(grp["ang_curv"].iloc[0])
        sp_ok = grp.loc[grp["speed_imputation"] == 0, "mean_speed"].to_numpy()
        if len(sp_ok) < 100:
            sp_ok = grp["mean_speed"].to_numpy()
        in_ok = grp.loc[grp["intensity_imputation"] == 0, "intTot"].to_numpy()
        if len(in_ok) < 100:
            in_ok = grp["intTot"].to_numpy()
        vff_g[s, pi] = max(float(np.quantile(sp_ok, 0.85)), 40.0)
        cap_g[s, pi] = max(float(np.quantile(in_ok, 0.98)), 10.0)
    del df_tr

    dcar_up_g = np.zeros((2, P), dtype=np.float32)
    dcar_dn_g = np.zeros((2, P), dtype=np.float32)
    dcurv_up_g = np.zeros((2, P), dtype=np.float32)
    dcar_up_g[1, 1:] = car_g[1, 1:] - car_g[1, :-1]
    dcar_dn_g[1, :-1] = car_g[1, 1:] - car_g[1, :-1]
    dcurv_up_g[1, 1:] = np.abs(curv_g[1, 1:]) - np.abs(curv_g[1, :-1])
    dcar_up_g[0, :-1] = car_g[0, :-1] - car_g[0, 1:]
    dcar_dn_g[0, 1:] = car_g[0, :-1] - car_g[0, 1:]
    dcurv_up_g[0, :-1] = np.abs(curv_g[0, :-1]) - np.abs(curv_g[0, 1:])

    df["v_ff_static"] = vff_g[s_idx, p_idx]
    df["cap_static"] = cap_g[s_idx, p_idx]
    df["dcar_up"] = dcar_up_g[s_idx, p_idx]
    df["dcar_dn"] = dcar_dn_g[s_idx, p_idx]
    df["dcurv_up"] = dcurv_up_g[s_idx, p_idx]

    # 2. Dense observed traffic & physical instability targets (Stage-1 targets ONLY!)
    spd_g = to_grid(df["mean_speed"].to_numpy(), fill=np.nan)
    vol_g = to_grid(df["intTot"].to_numpy(), fill=np.nan)
    hvf_g = to_grid((df["intP"] / np.maximum(df["intTot"], 1.0)).to_numpy(), fill=np.nan)
    spd_imp_g = to_grid(df["speed_imputation"].to_numpy(), fill=1.0)
    int_imp_g = to_grid(df["intensity_imputation"].to_numpy(), fill=1.0)

    spd_pad = np.concatenate([np.repeat(spd_g[:1], 3, axis=0), spd_g], axis=0)
    w0, w1, w2, w3 = spd_pad[0:T], spd_pad[1:T + 1], spd_pad[2:T + 2], spd_pad[3:T + 3]
    w_mean = (w0 + w1 + w2 + w3) * 0.25
    w_var = ((w0 - w_mean) ** 2 + (w1 - w_mean) ** 2 + (w2 - w_mean) ** 2 + (w3 - w_mean) ** 2) / 3.0
    obs_std4_g = np.sqrt(np.maximum(w_var, 0.0)).astype(np.float32)
    del spd_pad, w0, w1, w2, w3, w_mean, w_var

    d1_g = np.zeros_like(spd_g)
    d1_g[1:] = spd_g[1:] - spd_g[:-1]
    d1_g[~step_ok] = 0.0
    d1_min3 = np.minimum(d1_g, np.minimum(np.roll(d1_g, 1, axis=0), np.roll(d1_g, 2, axis=0)))
    d1_min3[:2] = 0.0
    obs_decel_g = (d1_min3 < -10.0).astype(np.float32)
    del d1_g, d1_min3

    spd_dn1_g = shift_dir(spd_g, +1)
    spd_dn2_g = shift_dir(spd_g, +2)
    spd_up1_g = shift_dir(spd_g, -1)

    shock_up_g = np.maximum(0.0, spd_up1_g - spd_g).astype(np.float32)
    shock_dn_g = np.maximum(0.0, spd_g - spd_dn1_g).astype(np.float32)
    spatial_drop_max_g = np.maximum(0.0, spd_g - np.minimum(spd_dn1_g, spd_dn2_g)).astype(np.float32)
    # Physical queue-tail shockwave: approaching traffic (>80 km/h) slamming into downstream queue (<65 km/h)
    obs_qtail_g = ((spd_g > 80.0) & (spd_dn1_g < 65.0) & ((spd_g - spd_dn1_g) > 20.0)).astype(np.float32)
    obs_cong60_g = (spd_g < 60.0).astype(np.float32)

    df["obs_speed"] = df["mean_speed"]
    df["obs_vol"] = df["intTot"]
    df["obs_vol_per_lane"] = (df["intTot"] / np.maximum(df["car"], 1.0)).astype(np.float32)
    df["obs_hv_frac"] = (df["intP"] / np.maximum(df["intTot"], 1.0)).astype(np.float32)
    df["obs_q_over_cap"] = (df["intTot"] / df["cap_static"]).astype(np.float32)
    df["obs_cong60"] = (df["mean_speed"] < 60.0).astype(np.float32)
    df["obs_cong80"] = (df["mean_speed"] < 80.0).astype(np.float32)
    df["obs_cong_rel"] = (df["mean_speed"] < 0.70 * df["v_ff_static"]).astype(np.float32)
    df["obs_speed_std4"] = np.nan_to_num(from_grid(obs_std4_g), nan=0.0).astype(np.float32)
    df["obs_decel_shock"] = np.nan_to_num(from_grid(obs_decel_g), nan=0.0).astype(np.float32)
    df["obs_shock_up"] = np.nan_to_num(from_grid(shock_up_g), nan=0.0).astype(np.float32)
    df["obs_shock_dn"] = np.nan_to_num(from_grid(shock_dn_g), nan=0.0).astype(np.float32)
    # 3 physical Stage-1 targets
    df["obs_queue_tail"] = np.nan_to_num(from_grid(obs_qtail_g), nan=0.0).astype(np.float32)
    df["obs_speed_deficit_lim"] = np.maximum(0.0, df["geo_maxspeed_kmh"] - df["mean_speed"]).astype(np.float32)
    df["obs_spatial_drop_max"] = np.nan_to_num(from_grid(spatial_drop_max_g), nan=0.0).astype(np.float32)

    del spd_dn1_g, spd_dn2_g, spd_up1_g, shock_up_g, shock_dn_g, spatial_drop_max_g

    # 3. Strictly 72-h-admissible historical traffic state
    # Mask imputed observations to NaN before computing historical lags & trailing regimes
    spd_clean_g = np.where(spd_imp_g == 0.0, spd_g, np.nan).astype(np.float32)
    vol_clean_g = np.where(int_imp_g == 0.0, vol_g, np.nan).astype(np.float32)
    hvf_clean_g = np.where(int_imp_g == 0.0, hvf_g, np.nan).astype(np.float32)
    c60_clean_g = np.where(spd_imp_g == 0.0, obs_cong60_g, np.nan).astype(np.float32)
    std_clean_g = np.where(spd_imp_g == 0.0, obs_std4_g, np.nan).astype(np.float32)
    dec_clean_g = np.where(spd_imp_g == 0.0, obs_decel_g, np.nan).astype(np.float32)
    qtl_clean_g = np.where(spd_imp_g == 0.0, obs_qtail_g, np.nan).astype(np.float32)

    # Exact timestamp-verified 7-day (168h) and 14-day (336h) lags, smoothed over +-10min (5 bins)
    def exact_lag_smooth(g: np.ndarray, days_lag: int) -> np.ndarray:
        lag_ns = np.timedelta64(days_lag, "D")
        target_ts = unique_t - lag_ns
        idx_l = np.searchsorted(unique_t, target_ts)
        idx_c = np.clip(idx_l, 0, T - 1)
        # Verify exact match within 5 minutes AND strictly <= t - 72h!
        diff_min = np.abs((unique_t[idx_c] - target_ts).astype("timedelta64[m]").astype(np.int64))
        ok = (idx_l < T) & (diff_min <= 5) & ((unique_t - unique_t[idx_c]) >= np.timedelta64(72, "h"))
        out = np.full((T, 2, P), np.nan, dtype=np.float32)
        valid_t = np.flatnonzero(ok)
        if len(valid_t) == 0:
            return out
        # 5-step centered average at the lagged timestamp [idx-2 .. idx+2], strictly <= t - 72h
        src = idx_c[valid_t]
        acc = np.zeros((len(valid_t), 2, P), dtype=np.float32)
        cnt = np.zeros((len(valid_t), 2, P), dtype=np.float32)
        for off in (-2, -1, 0, 1, 2):
            j = np.clip(src + off, 0, T - 1)
            # Safety guard: ensure j is still strictly <= t - 72h
            safe = (unique_t[valid_t] - unique_t[j]) >= np.timedelta64(72, "h")
            vals = g[j]
            m = np.isfinite(vals) & safe[:, None, None]
            acc += np.where(m, vals, 0.0)
            cnt += m.astype(np.float32)
        out[valid_t] = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
        return out

    df["hist_lag7d_speed"] = from_grid(exact_lag_smooth(spd_clean_g, 7))
    df["hist_lag7d_vol"] = from_grid(exact_lag_smooth(vol_clean_g, 7))
    df["hist_lag7d_cong60"] = from_grid(exact_lag_smooth(c60_clean_g, 7))
    df["hist_lag7d_std4"] = from_grid(exact_lag_smooth(std_clean_g, 7))

    df["hist_lag14d_speed"] = from_grid(exact_lag_smooth(spd_clean_g, 14))
    df["hist_lag14d_vol"] = from_grid(exact_lag_smooth(vol_clean_g, 14))
    df["hist_lag14d_cong60"] = from_grid(exact_lag_smooth(c60_clean_g, 14))

    # Strictly causal trailing 28-day [d-31 .. d-3] hourly x weekday/weekend regime (ending >= 72h prior!)
    ts_pd = pd.to_datetime(unique_t)
    t_day = np.asarray(ts_pd.year * 10000 + ts_pd.month * 100 + ts_pd.day, dtype=np.int32)
    t_hor = np.asarray(ts_pd.hour, dtype=np.int8)
    t_wknd = np.asarray(ts_pd.dayofweek >= 5, dtype=np.int8)

    uniq_days = np.sort(np.unique(t_day))
    D = len(uniq_days)
    d_idx_t = np.searchsorted(uniq_days, t_day)
    day_wknd = np.zeros(D, dtype=np.int8)
    day_wknd[d_idx_t] = t_wknd

    # Since unique_t is strictly sorted, (d_idx_t, t_hor) blocks are contiguous -> O(T) via reduceat!
    dh_code = d_idx_t.astype(np.int32) * 24 + t_hor.astype(np.int32)
    dh_starts = np.flatnonzero(np.concatenate([[True], dh_code[1:] != dh_code[:-1]]))
    dh_d = d_idx_t[dh_starts]
    dh_h = t_hor[dh_starts]

    def build_daily_hour_cube(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast vectorized (T, 2, P) -> (D, 24, 2, P) sum & count."""
        m = np.isfinite(g)
        vals = np.where(m, g, 0.0).astype(np.float64)
        s_red = np.add.reduceat(vals, dh_starts, axis=0)
        c_red = np.add.reduceat(m.astype(np.float32), dh_starts, axis=0)
        s_cube = np.zeros((D, 24, 2, P), dtype=np.float64)
        c_cube = np.zeros((D, 24, 2, P), dtype=np.float32)
        s_cube[dh_d, dh_h] = s_red
        c_cube[dh_d, dh_h] = c_red
        return s_cube, c_cube

    def trailing_28d_feature(g: np.ndarray) -> np.ndarray:
        """For each day d, compute mean over strictly past days k in [d-31, d-4]
        (ending d-4 23:55, strictly >= 72h before day d 00:00 under daily d-3 00:00 issuance!)
        matching day_wknd[k] == day_wknd[d] (fallback: all days in [d-31, d-4])."""
        s_cube, c_cube = build_daily_hour_cube(g)
        # Prefix sums split by wknd in {0, 1} for O(D) window sums!
        out_dh = np.full((D, 24, 2, P), np.nan, dtype=np.float32)
        # Cumsums over D axis (pad 1 at start)
        cs_all_s = np.concatenate([np.zeros((1, 24, 2, P)), np.cumsum(s_cube, axis=0)], axis=0)
        cs_all_c = np.concatenate([np.zeros((1, 24, 2, P), dtype=np.float32), np.cumsum(c_cube, axis=0)], axis=0)
        cs_w_s, cs_w_c = {}, {}
        for w in (0, 1):
            wm = (day_wknd == w).astype(np.float64)[:, None, None, None]
            cs_w_s[w] = np.concatenate([np.zeros((1, 24, 2, P)), np.cumsum(s_cube * wm, axis=0)], axis=0)
            cs_w_c[w] = np.concatenate([np.zeros((1, 24, 2, P), dtype=np.float32), np.cumsum(c_cube * wm.astype(np.float32), axis=0)], axis=0)
        for d in range(D):
            hi = d - 3   # exclusive upper index -> includes up to d-4 23:55 (>= 72h strictly before day d 00:00!)
            if hi <= 0:
                continue
            lo = max(0, d - 31)
            w = int(day_wknd[d])
            sw = cs_w_s[w][hi] - cs_w_s[w][lo]
            cw = cs_w_c[w][hi] - cs_w_c[w][lo]
            sa = cs_all_s[hi] - cs_all_s[lo]
            ca = cs_all_c[hi] - cs_all_c[lo]
            # Prefer matching weekday/weekend if >= 6 valid 5-min obs; else all-day trailing window
            use_w = cw >= 6.0
            mean_val = np.where(use_w, sw / np.maximum(cw, 1.0), np.where(ca >= 6.0, sa / np.maximum(ca, 1.0), np.nan))
            out_dh[d] = mean_val.astype(np.float32)
        return out_dh[d_idx_t, t_hor]  # (T, 2, P)

    df["hist_t28d_speed"] = from_grid(trailing_28d_feature(spd_clean_g))
    df["hist_t28d_vol"] = from_grid(trailing_28d_feature(vol_clean_g))
    df["hist_t28d_hv_frac"] = from_grid(trailing_28d_feature(hvf_clean_g))
    df["hist_t28d_cong60"] = from_grid(trailing_28d_feature(c60_clean_g))
    df["hist_t28d_std4"] = from_grid(trailing_28d_feature(std_clean_g))
    df["hist_t28d_decel"] = from_grid(trailing_28d_feature(dec_clean_g))
    df["hist_t28d_qtail"] = from_grid(trailing_28d_feature(qtl_clean_g))

    # Strictly causal corridor demand trend: mean volume [d-11..d-4] / [d-39..d-12] (ends d-4 23:55, strictly < d-3 00:00!)
    day_vol_mean = np.full(D, np.nan, dtype=np.float64)
    for d in range(D):
        tm = d_idx_t == d
        vals = vol_clean_g[tm]
        ok = np.isfinite(vals)
        if ok.sum() > 100:
            day_vol_mean[d] = float(vals[ok].mean())
    trend_d = np.ones(D, dtype=np.float32)
    for d in range(D):
        if d >= 12:
            rec = day_vol_mean[max(0, d - 11):d - 3]
            base = day_vol_mean[max(0, d - 39):d - 11]
            rec = rec[np.isfinite(rec)]
            base = base[np.isfinite(base)]
            if len(rec) >= 3 and len(base) >= 7 and base.mean() > 1.0:
                trend_d[d] = float(np.clip(rec.mean() / base.mean(), 0.5, 2.0))
    df["hist_corridor_vol_trend"] = trend_d[d_idx_t[t_idx]]

    del (
        spd_g, vol_g, hvf_g, spd_imp_g, int_imp_g, obs_std4_g, obs_decel_g, obs_qtail_g, obs_cong60_g,
        spd_clean_g, vol_clean_g, hvf_clean_g, c60_clean_g, std_clean_g, dec_clean_g, qtl_clean_g,
    )
    gc.collect()

    # 4. 72-h admissible weather dynamics & mob_esp lead/lag
    prec_g = np.nan_to_num(to_grid(df["3d_fcst_precipitation"].to_numpy(), fill=0.0), nan=0.0)
    csum = np.cumsum(prec_g, axis=0, dtype=np.float64)

    def rolling_sum(k: int) -> np.ndarray:
        out = csum.copy()
        out[k:] = csum[k:] - csum[:-k]
        return out.astype(np.float32)

    rain_1h_g = rolling_sum(12)
    rain_3h_g = rolling_sum(36)
    rain_6h_g = rolling_sum(72)
    rain_24h_g = rolling_sum(288)
    prior_dry_24h_g = ((rain_24h_g - rain_1h_g) < 0.2).astype(np.float32)
    is_rain_g = (prec_g > 0.1).astype(np.float32)
    first_rain_g = (is_rain_g * prior_dry_24h_g).astype(np.float32)
    wet_1h_g = (rain_1h_g > 0.1).astype(np.float32)
    prec_delta_1h_g = np.zeros_like(prec_g)
    prec_delta_1h_g[12:] = prec_g[12:] - prec_g[:-12]

    df["is_raining"] = from_grid(is_rain_g)
    df["is_heavy_rain"] = (df["3d_fcst_precipitation"] > 2.5).astype(np.float32)
    df["rain_cum_3h"] = from_grid(rain_3h_g)
    df["rain_cum_6h"] = from_grid(rain_6h_g)
    df["wet_pavement_1h"] = from_grid(wet_1h_g)
    df["first_rain_after_dry"] = from_grid(first_rain_g)
    df["precip_delta_1h"] = from_grid(prec_delta_1h_g)
    del (
        prec_g, csum, rain_1h_g, rain_3h_g, rain_6h_g, rain_24h_g,
        prior_dry_24h_g, is_rain_g, first_rain_g, wet_1h_g, prec_delta_1h_g,
    )

    mob_g = np.nan_to_num(to_grid(df["mob_esp"].to_numpy(), fill=0.0), nan=0.0)
    mob_lead24 = np.zeros_like(mob_g)
    mob_lag24 = np.zeros_like(mob_g)
    if T > 288:
        mob_lead24[:-288] = mob_g[288:]
        mob_lag24[288:] = mob_g[:-288]
    df["mob_esp_lead24h"] = from_grid(mob_lead24)
    df["mob_esp_lag24h"] = from_grid(mob_lag24)
    df["mob_esp_x_sen"] = (df["mob_esp"] * (2.0 * df["sen"].astype(np.float32) - 1.0)).astype(np.float32)
    del mob_g, mob_lead24, mob_lag24

    # 5. Derived weather, geometry, cyclical calendar, rich holiday/truck-ban calendar & solar
    df["wind_gust_excess"] = (df["3d_fcst_wind_gusts_10m"] - df["3d_fcst_wind_speed_10m"]).astype(np.float32)
    df["low_visibility_proxy"] = ((df["3d_fcst_cloud_cover"] > 80.0) & (df["3d_fcst_precipitation"] > 0.1)).astype(np.float32)
    df["temp_near_freezing"] = ((df["3d_fcst_temperature_2m"] >= -2.0) & (df["3d_fcst_temperature_2m"] <= 2.0)).astype(np.float32)
    df["wet_curve_risk"] = (df["wet_pavement_1h"] * np.abs(df["ang_curv"])).astype(np.float32)
    df["wet_descent_risk"] = (df["wet_pavement_1h"] * np.abs(df["ang_pend_neg"])).astype(np.float32)
    df["cold_curve_risk"] = (df["temp_near_freezing"] * np.abs(df["ang_curv"])).astype(np.float32)
    df["rain_x_mob_esp"] = (df["is_raining"] * df["mob_esp"]).astype(np.float32)
    df["wet_junc_risk"] = (df["wet_pavement_1h"] * df["junc_prox_inv"]).astype(np.float32)

    two_pi = np.float32(2.0 * np.pi)
    doy = df["dat"].dt.dayofyear.to_numpy(dtype=np.float32)
    mod = df["hor"].to_numpy(dtype=np.float32) * 60.0 + df["5min"].to_numpy(dtype=np.float32)
    dow = df["diaSem"].to_numpy(dtype=np.float32)
    df["min_of_day"] = mod.astype(np.float32)
    df["doy_sin"] = np.sin(two_pi * doy / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(two_pi * doy / 365.25).astype(np.float32)
    df["hor_sin"] = np.sin(two_pi * mod / 1440.0).astype(np.float32)
    df["hor_cos"] = np.cos(two_pi * mod / 1440.0).astype(np.float32)
    df["dow_sin"] = np.sin(two_pi * dow / 7.0).astype(np.float32)
    df["dow_cos"] = np.cos(two_pi * dow / 7.0).astype(np.float32)
    df["is_weekend"] = (df["diaSem"] >= 5).astype(np.float32)
    df["is_friday"] = (df["diaSem"] == 4).astype(np.float32)
    df["is_sunday"] = (df["diaSem"] == 6).astype(np.float32)
    df["is_peak_hour"] = df["hor"].isin([7, 8, 9, 17, 18, 19, 20]).astype(np.float32)
    df["daytype"] = np.where(
        df["diaSem"] <= 3, 0, np.where(df["diaSem"] == 4, 1, np.where(df["diaSem"] == 5, 2, 3))
    ).astype(np.int8)
    df["hor_band"] = (df["hor"] // 3).astype(np.int8)

    # Deterministic Catalan/Spanish holiday calendar + AP-7 truck restriction window
    day_arr = df["day_int"].to_numpy()
    dates_u = pd.to_datetime(np.unique(day_arr).astype(str), format="%Y%m%d")
    hol_set = CAT_HOLIDAYS_2024_2025
    prev_hol_set = {int((pd.Timestamp(str(h)) - pd.Timedelta(days=1)).strftime("%Y%m%d")) for h in hol_set}
    next_hol_set = {int((pd.Timestamp(str(h)) + pd.Timedelta(days=1)).strftime("%Y%m%d")) for h in hol_set}
    # Bridge day: weekday (Mon-Fri) sandwiched between holiday and weekend
    bridge_set = set()
    for dts in dates_u:
        di = int(dts.strftime("%Y%m%d"))
        if di not in hol_set and dts.dayofweek < 5:
            p1 = int((dts - pd.Timedelta(days=1)).strftime("%Y%m%d"))
            n1 = int((dts + pd.Timedelta(days=1)).strftime("%Y%m%d"))
            if (dts.dayofweek == 0 and n1 in hol_set) or (dts.dayofweek == 4 and p1 in hol_set):
                bridge_set.add(di)

    is_hol = np.isin(day_arr, list(hol_set)).astype(np.float32)
    df["is_holiday"] = is_hol
    df["is_day_before_holiday"] = np.isin(day_arr, list(prev_hol_set)).astype(np.float32)
    df["is_day_after_holiday"] = np.isin(day_arr, list(next_hol_set)).astype(np.float32)
    df["is_bridge_day"] = np.isin(day_arr, list(bridge_set)).astype(np.float32)
    df["is_summer_peak"] = (((df["mes"] == 7) & (df["dia"] >= 15)) | (df["mes"] == 8)).astype(np.float32)
    df["is_truck_ban_window"] = (
        ((df["is_sunday"] == 1.0) | (is_hol == 1.0)) & (df["hor"] >= 17) & (df["hor"] <= 22)
    ).astype(np.float32)

    solar = compute_solar_features(
        df["dat"].to_numpy(),
        df["sen"].to_numpy(dtype=np.int8),
        df["3d_fcst_cloud_cover"].to_numpy(dtype=np.float32),
    )
    for k, v in solar.items():
        df[k] = v

    # Precompute exact per-day contiguous [d_lo, d_hi) slices so NO window, lead, or smoothing ever crosses midnight d -> d+1!
    d_cuts = np.flatnonzero(np.concatenate([[True], d_idx_t[1:] != d_idx_t[:-1], [True]]))
    day_slices = [(int(d_cuts[i]), int(d_cuts[i + 1])) for i in range(len(d_cuts) - 1)]
    day_lo_t = np.zeros(T, dtype=np.int32)
    day_hi_t = np.zeros(T, dtype=np.int32)
    for d_lo, d_hi in day_slices:
        day_lo_t[d_lo:d_hi] = d_lo
        day_hi_t[d_lo:d_hi] = d_hi - 1

    grid_info = dict(
        unique_t=unique_t,
        unique_pks=unique_pks,
        T=T,
        P=P,
        t_idx=t_idx,
        p_idx=p_idx,
        s_idx=s_idx,
        step_ok=step_ok,
        d_idx_t=d_idx_t,
        day_slices=day_slices,
        day_lo_t=day_lo_t,
        day_hi_t=day_hi_t,
    )
    df = df.copy()  # De-fragment DataFrame once so downstream NumPy extractions are instant!
    timer.log("Targets, road geometry, calendar, and >=72h traffic history (ending d-4 23:55) complete.")
    return df, grid_info


