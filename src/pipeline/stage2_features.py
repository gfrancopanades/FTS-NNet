#!/usr/bin/env python3
"""Stage-2 feature definitions shared by every classifier arm.

S1_PRED_COLS            the 16 Stage-1 forecast columns (hat_*), in head order
STAGE1_TASKS_V2         observed target, forecast column, objective and imputation mask of each head
DIRECT_COV_V2_NOHIST    covariates known 72 h ahead: calendar, mobility, 72-h weather forecast, static road geometry
                        and the five empirical-Bayes crash rates (BL-E9, BL-E10)
DIRECT_COV_V2_FULL      the same + the traffic history recorded >= 72 h earlier (BL-E7, BL-E8)
S1_DERIVED_V2           the forecast and quantities derived from it (neighbour gradients, ratios to free flow, ...)
compute_s1_derived_features   builds S1_DERIVED_V2 from the forecast columns on the (T, 2, P) grid
MONOTONE_MAP_V2         expected sign of selected features (BL-T3)
The proposed Stage 2 reads DIRECT_COV_V2_FULL + S1_DERIVED_V2 (150 features).
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from ap7_features import CAL_EXTRA_COLS, HIST_72H_COLS, NEW_GEOM_COLS, Timer

RNG_SEED = 42
NEG_SAMPLE_RATE = 0.15  # share of the negative training rows kept (all positives are kept)


# 16 Stage-1 physical exposure & instability heads (target_col, pred_col, objective, extra, mask_kind)
# mask_kind: "spd" -> speed_imputation==0, "int" -> intensity_imputation==0
STAGE1_TASKS_V2 = [
    ("obs_speed",             "hat_speed",             "regression", {},               "spd"),
    ("obs_vol",               "hat_vol",               "regression", {},               "int"),
    ("obs_vol_per_lane",      "hat_vol_per_lane",      "regression", {},               "int"),
    ("obs_hv_frac",           "hat_hv_frac",           "regression", {},               "int"),
    ("obs_q_over_cap",        "hat_q_over_cap",        "regression", {},               "int"),
    ("obs_cong60",            "hat_p_cong60",          "binary",     {},               "spd"),
    ("obs_cong80",            "hat_p_cong80",          "binary",     {},               "spd"),
    ("obs_cong_rel",          "hat_p_cong_rel",        "binary",     {},               "spd"),
    ("obs_speed",             "hat_speed_q10",         "quantile",   {"alpha": 0.10},  "spd"),
    ("obs_speed_std4",        "hat_speed_std4",        "regression", {},               "spd"),
    ("obs_decel_shock",       "hat_p_decel",           "binary",     {},               "spd"),
    ("obs_shock_up",          "hat_shock_up",          "regression", {},               "spd"),
    ("obs_shock_dn",          "hat_shock_dn",          "regression", {},               "spd"),
    # 3 new physical freeway crash-mechanism heads
    ("obs_queue_tail",        "hat_p_qtail",           "binary",     {},               "spd"),
    ("obs_speed_deficit_lim", "hat_speed_deficit_lim", "regression", {},               "spd"),
    ("obs_spatial_drop_max",  "hat_spatial_drop_max",  "regression", {},               "spd"),
]

S1_PRED_COLS = [t[1] for t in STAGE1_TASKS_V2]

DIRECT_COV_V2_NOHIST = [
    "sen", "pk", "loc_id", "car", "ang_curv", "ang_pend_pos", "ang_pend_neg", "segment",
    "dcar_up", "dcar_dn", "dcurv_up", "v_ff_static", "cap_static",
    *NEW_GEOM_COLS,
    "doy_sin", "doy_cos", "hor_sin", "hor_cos", "dow_sin", "dow_cos",
    "min_of_day", "diaSem", "hor", "is_weekend", "is_friday", "is_sunday", "is_peak_hour",
    "mob_esp", "mob_esp_lead24h", "mob_esp_lag24h", "mob_esp_x_sen",
    *CAL_EXTRA_COLS,
    "3d_fcst_temperature_2m", "3d_fcst_precipitation", "3d_fcst_snowfall",
    "3d_fcst_cloud_cover", "3d_fcst_wind_speed_10m", "3d_fcst_wind_gusts_10m",
    "3d_fcst_rain_binary", "is_raining", "is_heavy_rain", "wind_gust_excess",
    "low_visibility_proxy", "temp_near_freezing",
    "rain_cum_3h", "rain_cum_6h", "wet_pavement_1h", "first_rain_after_dry", "precip_delta_1h",
    "wet_curve_risk", "wet_descent_risk", "cold_curve_risk", "rain_x_mob_esp", "wet_junc_risk",
    "sun_elev", "sun_az", "is_dark", "is_twilight", "sun_glare",
    "eb_sen_pk", "eb_sen_pk_kern", "eb_sen_pk_hb_dt", "eb_sen_pk_hor_dt", "eb_sen_pk_hb_rain",
]

DIRECT_COV_V2_FULL = DIRECT_COV_V2_NOHIST + HIST_72H_COLS

S1_DERIVED_V2 = [
    *S1_PRED_COLS,
    # Physical ratios & geometry-traffic interactions (including entrance/exit & speed-limit!)
    "log_hat_vol", "hat_hv_vol", "hat_v_over_vff", "hat_v_over_limit",
    "hat_occ_proxy", "hat_speed_tail_gap",
    "hat_wet_x_cong", "hat_curv_x_shock", "hat_exposure_x_cong", "hat_exposure_x_turb",
    "hat_exposure_x_qtail", "hat_vol_x_junc", "hat_hv_x_junc", "hat_cong_x_junc",
    "hat_decel_x_limdrop", "hat_vol_x_weave",
    # 3D Corridor context purely from Stage-1 forecasted surface
    "hat_p_cong60_dn1", "hat_p_cong60_dn2", "hat_p_cong60_up1",
    "hat_p_qtail_dn1", "hat_p_qtail_up1",
    "hat_speed_dn1", "hat_speed_drop_dn1", "hat_std4_corridor_max",
    "hat_vol_ramp_30m", "hat_p_cong60_ramp_30m", "hat_exposure_x_dn_cong",
]

MONOTONE_MAP_V2 = {
    "hat_vol": +1,
    "hat_vol_per_lane": +1,
    "hat_q_over_cap": +1,
    "hat_p_cong60": +1,
    "hat_p_cong80": +1,
    "hat_p_cong_rel": +1,
    "hat_speed_std4": +1,
    "hat_p_decel": +1,
    "hat_p_qtail": +1,
    "hat_shock_up": +1,
    "hat_spatial_drop_max": +1,
    "hat_p_cong60_dn1": +1,
    "hat_std4_corridor_max": +1,
    "3d_fcst_precipitation": +1,
    "eb_sen_pk_kern": +1,
    "eb_sen_pk_hor_dt": +1,
}


def compute_s1_derived_features(df: pd.DataFrame, grid_info: dict, timer: Timer) -> pd.DataFrame:
    """Compute physical interactions + entrance/exit interactions + 3D corridor context
    purely from the Stage-1 72-h forecast surface (de-fragmented single concat!)."""
    hat_vol = df["hat_vol"].to_numpy(dtype=np.float32)
    hat_spd = df["hat_speed"].to_numpy(dtype=np.float32)
    hat_hvf = df["hat_hv_frac"].to_numpy(dtype=np.float32)
    hat_c60 = df["hat_p_cong60"].to_numpy(dtype=np.float32)
    hat_std = df["hat_speed_std4"].to_numpy(dtype=np.float32)
    hat_qtl = df["hat_p_qtail"].to_numpy(dtype=np.float32)
    hat_dec = df["hat_p_decel"].to_numpy(dtype=np.float32)
    junc_inv = df["junc_prox_inv"].to_numpy(dtype=np.float32)

    hat_hv_vol = (np.maximum(hat_vol, 0.0) * np.clip(hat_hvf, 0.0, 1.0)).astype(np.float32)
    new_cols: dict[str, np.ndarray] = {
        "log_hat_vol": np.log1p(np.maximum(hat_vol, 0.0)).astype(np.float32),
        "hat_hv_vol": hat_hv_vol,
        "hat_v_over_vff": (hat_spd / np.maximum(df["v_ff_static"].to_numpy(dtype=np.float32), 40.0)).astype(np.float32),
        "hat_v_over_limit": (hat_spd / np.maximum(df["geo_maxspeed_kmh"].to_numpy(dtype=np.float32), 50.0)).astype(np.float32),
        "hat_occ_proxy": (hat_vol / np.maximum(hat_spd, 10.0)).astype(np.float32),
        "hat_speed_tail_gap": np.maximum(0.0, hat_spd - df["hat_speed_q10"].to_numpy(dtype=np.float32)).astype(np.float32),
        "hat_wet_x_cong": (df["wet_pavement_1h"].to_numpy(dtype=np.float32) * hat_c60).astype(np.float32),
        "hat_curv_x_shock": (np.abs(df["ang_curv"].to_numpy(dtype=np.float32)) * df["hat_shock_up"].to_numpy(dtype=np.float32)).astype(np.float32),
        "hat_exposure_x_cong": (hat_vol * hat_c60).astype(np.float32),
        "hat_exposure_x_turb": (hat_vol * hat_std).astype(np.float32),
        "hat_exposure_x_qtail": (hat_vol * hat_qtl).astype(np.float32),
        "hat_vol_x_junc": (hat_vol * junc_inv).astype(np.float32),
        "hat_hv_x_junc": (hat_hv_vol * junc_inv).astype(np.float32),
        "hat_cong_x_junc": (hat_c60 * junc_inv).astype(np.float32),
        "hat_decel_x_limdrop": (hat_dec * (df["maxspeed_drop_dn"].to_numpy(dtype=np.float32) + df["maxspeed_drop_up"].to_numpy(dtype=np.float32)) / 20.0).astype(np.float32),
        "hat_vol_x_weave": (hat_vol * df["is_weave_zone"].to_numpy(dtype=np.float32)).astype(np.float32),
    }

    T, P = grid_info["T"], grid_info["P"]
    ti, si, pi = grid_info["t_idx"], grid_info["s_idx"], grid_info["p_idx"]

    def to_g(arr: np.ndarray, fill: float = 0.0) -> np.ndarray:
        g = np.full((T, 2, P), fill, dtype=np.float32)
        g[ti, si, pi] = arr
        return g

    def shift_dir(g: np.ndarray, step: int) -> np.ndarray:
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

    cong_g = to_g(hat_c60, 0.0)
    qtail_g = to_g(hat_qtl, 0.0)
    spd_g = to_g(hat_spd, 100.0)
    std_g = to_g(hat_std, 0.0)
    vol_g = to_g(hat_vol, 0.0)

    cong_dn1 = shift_dir(cong_g, +1)
    cong_dn2 = shift_dir(cong_g, +2)
    cong_up1 = shift_dir(cong_g, -1)
    qtail_dn1 = shift_dir(qtail_g, +1)
    qtail_up1 = shift_dir(qtail_g, -1)
    spd_dn1 = shift_dir(spd_g, +1)
    std_dn1 = shift_dir(std_g, +1)
    std_up1 = shift_dir(std_g, -1)
    std_max = np.maximum(std_g, np.maximum(std_dn1, std_up1))

    vol_ramp = np.zeros_like(vol_g)
    cong_ramp = np.zeros_like(cong_g)
    if T > 6:
        vol_ramp[6:] = vol_g[6:] - vol_g[:-6]
        cong_ramp[6:] = cong_g[6:] - cong_g[:-6]

    c_dn1_v = cong_dn1[ti, si, pi]
    s_dn1_v = spd_dn1[ti, si, pi]
    new_cols.update({
        "hat_p_cong60_dn1": c_dn1_v,
        "hat_p_cong60_dn2": cong_dn2[ti, si, pi],
        "hat_p_cong60_up1": cong_up1[ti, si, pi],
        "hat_p_qtail_dn1": qtail_dn1[ti, si, pi],
        "hat_p_qtail_up1": qtail_up1[ti, si, pi],
        "hat_speed_dn1": s_dn1_v,
        "hat_speed_drop_dn1": np.maximum(0.0, hat_spd - s_dn1_v).astype(np.float32),
        "hat_std4_corridor_max": std_max[ti, si, pi],
        "hat_vol_ramp_30m": vol_ramp[ti, si, pi],
        "hat_p_cong60_ramp_30m": cong_ramp[ti, si, pi],
        "hat_exposure_x_dn_cong": (hat_vol * c_dn1_v).astype(np.float32),
    })

    # Drop existing versions if overwriting (e.g. v2a -> v2b) and concat once (zero fragmentation!)
    drop_ex = [c for c in new_cols if c in df.columns]
    if drop_ex:
        df = df.drop(columns=drop_ex)
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    del cong_g, qtail_g, spd_g, std_g, vol_g, cong_dn1, cong_dn2, cong_up1, qtail_dn1, qtail_up1
    del spd_dn1, std_dn1, std_up1, std_max, vol_ramp, cong_ramp, new_cols
    gc.collect()
    return df


# ---------------------------------------------------------------------------
# Main fold runner
# ---------------------------------------------------------------------------
