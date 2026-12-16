#!/usr/bin/env python3
"""Build the static road-geometry table (one row per kilometre post and direction: AP-7 pk 120..219, sen 0 = decreasing,
1 = increasing; 200 rows) from the road-attribute traces and the tabular export of the traffic authority, using only rows
before the study period (< 2024-04-04), so no study-period row is read.
Source folder: AP7_GEOMETRY_SRC (default dades/hpc_export_v2_full_202208_202507); output: <settings.DATA_DIR>/static_road_geometry.parquet,
read by src/pipeline/ap7_features.py.

Extracts:
  - Entrance/exit interchange topology (reconstructed exact junction PKs per direction,
    dist_up_junc_km, dist_dn_junc_km, min_junc_dist_km, n_junc_in_1km, n_junc_within_2km,
    junc_spacing_km, is_weave_zone)
  - Posted speed limit & transitions (geo_maxspeed_kmh, maxspeed_drop_up, maxspeed_drop_dn)
  - Bottleneck & geometric profile (geo_lanes, up5_lanes_min, lane_drop_dn1, lane_drop_up5,
    geo_slope_pct, up5_slope_mean, geo_curvature_1perm, up5_curvature_max,
    geo_radius_m, inv_radius, elevation_m, elev_diff_up, elev_diff_dn)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import DATA_DIR, REPO  # noqa: E402

HPC_DIR = Path(os.environ.get("AP7_GEOMETRY_SRC", REPO / "dades" / "hpc_export_v2_full_202208_202507"))
TAB_PATH = HPC_DIR / "ap7_tabular_accidents_202208_202507.csv"
TR_PATH = HPC_DIR / "ap7_ts_traces_202208_202507.csv"

OUT_DIR = DATA_DIR
OUT_PATH = OUT_DIR / "static_road_geometry.parquet"
CUTOFF_TS = "2024-04-04 00:00:00"


def cluster_junctions(vals: np.ndarray, tol: float = 0.25) -> np.ndarray:
    """Cluster noisy junction km estimates within `tol` km into canonical junction PKs."""
    vals = np.sort(vals[np.isfinite(vals)])
    if len(vals) == 0:
        return np.array([], dtype=np.float64)
    clusters = [[vals[0]]]
    for v in vals[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    # Require >= 2 supporting observations (or keep all if sparse)
    centers = [float(np.median(c)) for c in clusters if len(c) >= 2]
    return np.array(sorted(centers), dtype=np.float64)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    # 1. Exact integer-PK static road attributes from strictly pre-study (< 2024-04-04) traces
    print(f"[1/3] Extracting integer-PK static geometry from pre-study (< {CUTOFF_TS}) traces...")
    q_tr = f"""
        SELECT
            CASE WHEN sen = 'cre' THEN 1 ELSE 0 END AS sen,
            CAST(pk AS INTEGER) AS pk,
            MEDIAN(lanes) AS geo_lanes,
            MEDIAN(slope_pct) AS geo_slope_pct,
            MEDIAN(curvature_1perm) AS geo_curvature_1perm,
            MEDIAN(radius_m) AS geo_radius_m,
            MEDIAN(maxspeed_kmh) AS geo_maxspeed_kmh,
            MEDIAN(elevation_m) AS elevation_m,
            COUNT(*) AS n_trace_obs
        FROM read_csv_auto('{TR_PATH}')
        WHERE CAST(t0 AS TIMESTAMP) < TIMESTAMP '{CUTOFF_TS}'
          AND pk BETWEEN 120 AND 219
        GROUP BY 1, 2
        ORDER BY 1, 2
    """
    df_tr = con.execute(q_tr).df()
    print(f"  Trace geometry rows: {len(df_tr)} / 200 (min obs per cell={df_tr['n_trace_obs'].min()})")

    # 2. Junction distances & 5-km upstream bottleneck context from pre-study (< 2024-04-04) tabular records
    print(f"[2/3] Reconstructing exact directional entrance/exit junctions from pre-study (< {CUTOFF_TS}) tabular...")
    cols = [
        "t0", "year", "pk", "sen",
        "geo_lanes", "geo_slope_pct", "geo_curvature_1perm", "geo_radius_m", "geo_maxspeed_kmh",
        "up5_lanes_min", "up5_slope_mean", "up5_curvature_max",
        "dist_upstream_junction_km", "dist_downstream_junction_km",
    ]
    df_tab = pd.read_csv(TAB_PATH, usecols=cols, low_memory=False)
    t0_ts = pd.to_datetime(df_tab["t0"], errors="coerce")
    df_tab = df_tab[(t0_ts < pd.Timestamp(CUTOFF_TS)) & (df_tab["pk"].between(110.0, 230.0))].copy()
    assert pd.to_datetime(df_tab["t0"]).max() < pd.Timestamp(CUTOFF_TS), "Pre-study cutoff violated!"
    print(f"  Pre-study tabular rows: {len(df_tab):,} (max t0={pd.to_datetime(df_tab['t0']).max()})")
    df_tab["sen_id"] = df_tab["sen"].map({"dec": 0, "cre": 1}).astype(np.int8)

    # Verify direction sign of upstream/downstream junction distance on cre vs dec!
    # Reconstruct canonical directional junction PKs from the pre-study rows
    junc_by_sen: dict[int, np.ndarray] = {}
    for s in (0, 1):
        sub = df_tab[df_tab["sen_id"] == s]
        pkv = sub["pk"].to_numpy(dtype=np.float64)
        dup = sub["dist_upstream_junction_km"].to_numpy(dtype=np.float64)
        ddn = sub["dist_downstream_junction_km"].to_numpy(dtype=np.float64)
        if s == 1:  # cre: travel direction is increasing PK
            j_up = pkv - dup
            j_dn = pkv + ddn
        else:       # dec: travel direction is decreasing PK
            j_up = pkv + dup
            j_dn = pkv - ddn
        j_all = np.concatenate([j_up, j_dn])
        j_centers = cluster_junctions(j_all, tol=0.25)
        junc_by_sen[s] = j_centers
        # Cross-check reconstruction residual!
        res_up, res_dn = [], []
        for p, du, dd in zip(pkv, dup, ddn):
            if np.isfinite(du):
                if s == 1:
                    cands = j_centers[j_centers <= p + 0.15]
                    if len(cands):
                        res_up.append(abs((p - cands[-1]) - du))
                else:
                    cands = j_centers[j_centers >= p - 0.15]
                    if len(cands):
                        res_up.append(abs((cands[0] - p) - du))
            if np.isfinite(dd):
                if s == 1:
                    cands = j_centers[j_centers >= p - 0.15]
                    if len(cands):
                        res_dn.append(abs((cands[0] - p) - dd))
                else:
                    cands = j_centers[j_centers <= p + 0.15]
                    if len(cands):
                        res_dn.append(abs((p - cands[-1]) - dd))
        print(
            f"  sen={s}: reconstructed {len(j_centers)} canonical junctions in [110..230] | "
            f"median err up={np.median(res_up):.3f} km, dn={np.median(res_dn):.3f} km"
        )

    # Also aggregate up5_* directly from floor(pk) in [120..219] (with linear interpolation if any gap)
    df_tab["pk_int"] = np.floor(df_tab["pk"]).astype(np.int16)
    up5_agg = (
        df_tab[df_tab["pk_int"].between(120, 219)]
        .groupby(["sen_id", "pk_int"], as_index=False)
        .agg(
            up5_lanes_min=("up5_lanes_min", "median"),
            up5_slope_mean=("up5_slope_mean", "median"),
            up5_curvature_max=("up5_curvature_max", "median"),
            tab_dist_up_med=("dist_upstream_junction_km", "median"),
            tab_dist_dn_med=("dist_downstream_junction_km", "median"),
        )
        .rename(columns={"sen_id": "sen", "pk_int": "pk"})
    )

    # 3. Assemble complete 200-row lattice (sen in {0,1} x pk in 120..219)
    print("[3/3] Computing exact segment-level junction & bottleneck descriptors...")
    grid = pd.MultiIndex.from_product([[0, 1], range(120, 220)], names=["sen", "pk"]).to_frame(index=False)
    out = grid.merge(df_tr.drop(columns=["n_trace_obs"]), on=["sen", "pk"], how="left")
    out = out.merge(up5_agg, on=["sen", "pk"], how="left")

    # Fill any tiny missing up5_* via directional interpolation along PK
    for s in (0, 1):
        m = out["sen"] == s
        for col in [
            "geo_lanes", "geo_slope_pct", "geo_curvature_1perm", "geo_radius_m",
            "geo_maxspeed_kmh", "elevation_m", "up5_lanes_min", "up5_slope_mean",
            "up5_curvature_max",
        ]:
            out.loc[m, col] = out.loc[m, col].interpolate(limit_direction="both")

    # Compute exact junction distances at segment midpoint (pk + 0.5) AND within [pk, pk+1)
    dist_up = np.zeros(len(out), dtype=np.float32)
    dist_dn = np.zeros(len(out), dtype=np.float32)
    n_in_1km = np.zeros(len(out), dtype=np.float32)
    n_within_2km = np.zeros(len(out), dtype=np.float32)
    junc_spacing = np.zeros(len(out), dtype=np.float32)

    for i, r in enumerate(out.itertuples(index=False)):
        s = int(r.sen)
        pk0 = float(r.pk)
        mid = pk0 + 0.5
        jc = junc_by_sen[s]
        n_in_1km[i] = float(np.sum((jc >= pk0) & (jc < pk0 + 1.0)))
        n_within_2km[i] = float(np.sum((jc >= mid - 2.0) & (jc <= mid + 2.0)))
        if s == 1:  # cre: upstream <= mid, downstream >= mid
            ups = jc[jc <= mid]
            dns = jc[jc >= mid]
            du = float(mid - ups[-1]) if len(ups) else 10.0
            dd = float(dns[0] - mid) if len(dns) else 10.0
        else:       # dec: upstream >= mid, downstream <= mid
            ups = jc[jc >= mid]
            dns = jc[jc <= mid]
            du = float(ups[0] - mid) if len(ups) else 10.0
            dd = float(mid - dns[-1]) if len(dns) else 10.0
        # If a junction is directly inside [pk, pk+1), distance to nearest junction <= 0.5
        dist_up[i] = min(du, 10.0)
        dist_dn[i] = min(dd, 10.0)
        junc_spacing[i] = min(du + dd, 15.0)

    out["dist_up_junc_km"] = dist_up
    out["dist_dn_junc_km"] = dist_dn
    out["min_junc_dist_km"] = np.minimum(dist_up, dist_dn).astype(np.float32)
    out["junc_prox_inv"] = (1.0 / (0.25 + out["min_junc_dist_km"])).astype(np.float32)
    out["n_junc_in_1km"] = n_in_1km
    out["n_junc_within_2km"] = n_within_2km
    out["junc_spacing_km"] = junc_spacing
    out["is_weave_zone"] = (junc_spacing <= 2.2).astype(np.float32)

    # Directional spatial derivatives: speed-limit drops, lane drops, elevation gradient
    out["maxspeed_drop_up"] = np.float32(0.0)
    out["maxspeed_drop_dn"] = np.float32(0.0)
    out["lane_drop_dn1"] = np.float32(0.0)
    out["elev_grad_up"] = np.float32(0.0)
    out["elev_grad_dn"] = np.float32(0.0)

    for s in (0, 1):
        sub = out[out["sen"] == s].sort_values("pk")
        idx = sub.index.to_numpy()
        ms = sub["geo_maxspeed_kmh"].to_numpy(dtype=np.float32)
        ln = sub["geo_lanes"].to_numpy(dtype=np.float32)
        el = sub["elevation_m"].to_numpy(dtype=np.float32)
        if s == 1:  # cre: upstream = i-1, downstream = i+1
            ms_up = np.concatenate([ms[:1], ms[:-1]])
            ms_dn = np.concatenate([ms[1:], ms[-1:]])
            ln_dn = np.concatenate([ln[1:], ln[-1:]])
            el_up = np.concatenate([el[:1], el[:-1]])
            el_dn = np.concatenate([el[1:], el[-1:]])
        else:       # dec: upstream = i+1, downstream = i-1
            ms_up = np.concatenate([ms[1:], ms[-1:]])
            ms_dn = np.concatenate([ms[:1], ms[:-1]])
            ln_dn = np.concatenate([ln[:1], ln[:-1]])
            el_up = np.concatenate([el[1:], el[-1:]])
            el_dn = np.concatenate([el[:1], el[:-1]])
        # Positive drop means speed limit / lanes DECREASE going forward!
        out.loc[idx, "maxspeed_drop_up"] = np.maximum(0.0, ms_up - ms)
        out.loc[idx, "maxspeed_drop_dn"] = np.maximum(0.0, ms - ms_dn)
        out.loc[idx, "lane_drop_dn1"] = np.maximum(0.0, ln - ln_dn)
        out.loc[idx, "elev_grad_up"] = el - el_up
        out.loc[idx, "elev_grad_dn"] = el_dn - el

    out["lane_drop_up5"] = np.maximum(0.0, out["geo_lanes"] - out["up5_lanes_min"]).astype(np.float32)
    out["inv_radius"] = (1.0 / np.maximum(out["geo_radius_m"].fillna(5000.0), 100.0)).astype(np.float32)
    out = out.drop(columns=["tab_dist_up_med", "tab_dist_dn_med"])

    # Cast all float cols to float32 and verify zero NaNs
    for c in out.columns:
        if c not in ("sen", "pk"):
            out[c] = out[c].astype(np.float32)
    out["sen"] = out["sen"].astype(np.int8)
    out["pk"] = out["pk"].astype(np.int16)

    n_nan = int(out.isna().sum().sum())
    assert len(out) == 200, f"Expected 200 rows, got {len(out)}"
    assert n_nan == 0, f"Found {n_nan} NaNs in static geometry table!"

    out.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved {OUT_PATH} ({len(out)} rows, {len(out.columns)} cols, 0 NaNs)")
    print("Columns:", list(out.columns))
    print("\nSummary statistics:")
    print(out.describe().T[["min", "25%", "50%", "75%", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
