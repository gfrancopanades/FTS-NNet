#!/usr/bin/env python3
"""Supplementary analyses of the proposed system: Tables S1-S4, S5a and S6-S9, Table B.3 and Appendix D.

Proposed system: GNN-GRU (best of the 30-trial search, arm gnn_gru_t18) -> MLP + focal loss.
Test months May-September 2025 (rolling origin). Label: crash-affected state = logged SCT crash-affectation
stamps widened by +-15 min. Unless a table says otherwise, a number is computed per month and the five months
are averaged. "Flagged at c" = the month's top c of segment-intervals by predicted probability (the map read at
1 %, 5 % and 10 % coverage).

Parts and outputs (CSV + one markdown per part, in <tables>/supplementary):
  data              Table S1   dataset construction, label rebuild check, link to the SCT affectation log
  stage1_history    Table S2   what the >= 72-h-old traffic history and the other Stage-1 variants change
  incidents         Table S3   characteristics of the crash-affectation incidents (needs settings.SCT_FILE)
  positives         Table S4   when the positive cells occur relative to the incident's first stamp
  window            Table S5a  scores against labels with other time windows (models unchanged)
  hardneg           Table S6a  crash-affected cells against congested cells without any logged crash
  precursors        Table S6b  conditions before crash onsets against those before congestion onsets
  regimes           Table S7   positives by observed traffic regime
  congestion_scores Table S7a/b congestion maps used directly as crash scores; AUROC within congestion deciles
  extent            Table S8   detection by extent and duration of the crash impact
  merging           Table S9   incident counts and detection under other merging rules
  timing            Table B.3  timing and share of each detected incident
  forecast_vs_obs              forecast against observed traffic, and the maps built on each (Section 5.2)
  hparams           App. D     selected hyperparameters of the proposed forecaster and every arm's setting
usage: python supplementary_analyses.py PART [PART ...]       PART in PARTS, or 'all'
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
from mdtable import mdtable
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import BASE, BENCH, DATA_DIR, DATA_FILE, SCT_FILE, SUPP_DIR  # noqa: E402
from ap7_data import TRAIN_START, build_incidents, load_raw_stamps  # noqa: E402

OUT, R = SUPP_DIR, BENCH
SCT, CSV = str(SCT_FILE), str(DATA_DIR / DATA_FILE)
MS = [int(x) for x in (__import__("os").environ.get("RA_MS") or "202505 202506 202507 202508 202509").split()]
START = {m: pd.Timestamp(f"{m // 100}-{m % 100:02d}-01") for m in MS}
END = {m: START[m] + pd.offsets.MonthBegin(1) for m in MS}
PK0, P, STEP = 120, 100, pd.Timedelta(minutes=5)
COV = (0.01, 0.05, 0.10)
OBS = ["speed", "vol", "vol_per_lane", "hv_frac", "q_over_cap", "cong60", "cong80", "cong_rel", "speed_q10", "speed_std4",
       "decel_shock", "shock_up", "shock_dn", "queue_tail", "speed_deficit_lim", "spatial_drop_max"]
HAT = ["hat_speed", "hat_vol", "hat_vol_per_lane", "hat_hv_frac", "hat_q_over_cap", "hat_p_cong60", "hat_speed_std4", "hat_p_decel",
       "hat_shock_up", "hat_shock_dn", "hat_p_qtail", "hat_spatial_drop_max"]
ARMS = {"proposed": R / "stage2" / "gnn_gru_t18" / "mlp_focal",                   # GNN-GRU forecast -> MLP + focal
        "observed_E11": R / "stage2_observed" / "gnn_gru_t18" / "mlp_focal",      # observed traffic of the target interval
        "union": R / "stage2_union" / "gnn_gru_t18" / "mlp_focal",                # forecast + observed + their gap
        "pasttraffic_E7": R / "stage2_direct_hist" / "gnn_gru_t18" / "mlp_focal",     # covariates + traffic >= 72 h old
        "covariates_E10": R / "stage2_direct_nohist" / "gnn_gru_t18" / "mlp_focal",
        **{k: R / "e2e" / v for k, v in dict(e2e_obs_E0="e0_transformer_obs", e2e_obs_E1="e1_msgnn_obs", e2e_obs_E3="e3_lstm_obs",
                                             e2e_cov_E4="e4_lstm_cov", e2e_cov_E5="e5_transformer_cov", e2e_lag_E6="e6_lstm_lag").items()}}
KEYS = ["day_int", "sen", "pk", "ACCIDENT"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def md(name, title, frames, notes=""):
    """One markdown file per part: notes, then each table."""
    s = f"# {title}\n\n{notes.strip()}\n"
    for cap, f in frames:
        s += f"\n## {cap}\n\n" + mdtable(f) + "\n"
    (OUT / f"{name}.md").write_text(s)


# ----------------------------------------------------------------------------------------------- data access
_cache = {}


def month(m, obs=True, hat=True):
    """Every test cell of month m in one row order: keys, label, incident, arm scores, observed and forecast traffic."""
    if (m, obs, hat) in _cache:
        return _cache[m, obs, hat]
    b = pd.read_parquet(ARMS["proposed"] / f"fold_{m}" / "test.parquet", columns=["dat", "ym", *KEYS, "incident_id"])
    for a, d in ARMS.items():
        f = d / f"fold_{m}" / "test.parquet"
        if f.exists():
            t = pd.read_parquet(f, columns=[*KEYS, "p"])
            assert len(t) == len(b) and all(np.array_equal(t[c].to_numpy(), b[c].to_numpy()) for c in KEYS), (a, m)
            b["p_" + a] = t["p"].to_numpy(float)
    t = pd.read_parquet(BASE / "hotspot" / f"fold_{m}" / "test.parquet", columns=[*KEYS, "p"])      # BL-C10 (hotspot.py)
    assert all(np.array_equal(t[c].to_numpy(), b[c].to_numpy()) for c in KEYS); b["p_hotspot_C10"] = t["p"].to_numpy(float)
    b["t"] = ((b["dat"] - START[m]) // STEP).astype(np.int32); b["s"] = b["sen"].astype(np.int8); b["q"] = (b["pk"] - PK0).astype(np.int16)
    if obs:
        z = R / "cache" / str(m); k = pd.read_parquet(z / "keys.parquet", columns=["dat", "sen", "pk", "block_id", "t_ix", "s_ix", "p_ix"]); k = k[k["block_id"] == -1]
        assert all(np.array_equal(k[c].to_numpy(), b[c].to_numpy()) for c in ("dat", "sen", "pk"))
        t0, t1 = int(k["t_ix"].min()), int(k["t_ix"].max()) + 1; ti, si, pi = k["t_ix"].to_numpy() - t0, k["s_ix"].to_numpy(), k["p_ix"].to_numpy()
        Y = np.asarray(np.load(z / "Y.npy", mmap_mode="r")[t0:t1]); Mk = np.asarray(np.load(z / "M.npy", mmap_mode="r")[t0:t1])
        o, ok = Y[ti, si, pi], Mk[ti, si, pi].astype(bool)
        for i, n in enumerate(OBS):
            if n != "speed_q10":
                b["obs_" + n] = np.where(ok[:, i], o[:, i], np.nan)
        cols = [str(c) for c in np.load(z / "t.npz")["cols"]]
        b["vff"] = np.asarray(np.load(z / "X.npy", mmap_mode="r")[t0])[si, pi, cols.index("v_ff_static")]
        b["v_ratio"] = b["obs_speed"] / b["vff"]
    if hat:
        d = R / "stage1" / "gnn_gru_t18" / f"fold_{m}"
        s = pd.read_parquet(d / "s1_test.parquet", columns=["dat", "sen", "pk", *HAT]) if (d / "s1_test.parquet").exists() else \
            pd.read_parquet(d / "s1_all.parquet", columns=["dat", "sen", "pk", *HAT], filters=[("block_id", "==", -1)])
        assert all(np.array_equal(s[c].to_numpy(), b[c].to_numpy()) for c in ("dat", "sen", "pk"))
        for c in HAT:
            b[c] = s[c].to_numpy(np.float32)
    b["pct"] = b["p_proposed"].rank(pct=True).to_numpy() if "p_proposed" in b else np.nan
    _cache[m, obs, hat] = b
    return b


def grid_index(b):
    return (b["t"].to_numpy(np.int64) * 2 + b["s"].to_numpy()) * P + b["q"].to_numpy()


def stamps_in(m, margin_h=3):
    s = load_raw_stamps(str(START[m] - pd.Timedelta(hours=margin_h)), str(END[m] + pd.Timedelta(hours=margin_h)))
    s["t"] = ((s["dat"] - START[m]) // STEP).astype(np.int64); s["q"] = s["pk"] - PK0
    return s[(s["q"] >= 0) & (s["q"] < P)]


def stamp_grid(m, before=3, after=3, extra=None):
    """Dense (T, 2, P) label from the month's stamps: each stamp widened by `before`/`after` 5-min steps
    (extra: per-stamp additional steps after, e.g. the logged duration)."""
    s = stamps_in(m); T = int((END[m] - START[m]) // STEP); g = np.zeros((T, 2, P), bool)
    add = np.zeros(len(s), np.int64) if extra is None else extra(s)
    for t, sn, q, e in zip(s["t"].to_numpy(), s["sen"].to_numpy(), s["q"].to_numpy(), add):
        a, z = max(t - before, 0), min(t + after + e, T - 1)
        if z >= a:
            g[a:z + 1, sn, q] = True
    return g


def incidents(m):
    """Incidents of month m with the ids used by the pipeline (build_incidents over [TRAIN_START, month end))."""
    inc = build_incidents(load_raw_stamps(TRAIN_START, str(END[m])), merge_hours=2.0, pk_tol=2)
    b = month(m, obs=False, hat=False); ids = b.loc[b["incident_id"] >= 0, "incident_id"].unique()
    inc = inc[inc["incident_id"].isin(ids)].copy(); inc["ym"] = m
    return inc


def flags(p, c):
    return p >= np.quantile(p, 1 - c)


def mean_over_months(rows, by):
    """Mean over the test months; every lift is recomputed as mean AUPRC (or precision) / mean base rate, as in Table 2."""
    d = pd.DataFrame(rows)
    if "lift" in d and "auprc" in d and "base_rate" not in d:
        d["base_rate"] = d["auprc"] / d["lift"]
    if "top5_lift" in d:
        d["top5_precision"] = d["top5_lift"] * d["base_rate"]
    num = [c for c in d.columns if c not in by + ["ym"] and pd.api.types.is_numeric_dtype(d[c])]
    t = d.groupby(by, sort=False)[num].mean().reset_index()
    if "lift" in t:
        t["lift"] = t["auprc"] / t["base_rate"]
    if "top5_lift" in t:
        t["top5_lift"] = t["top5_precision"] / t["base_rate"]
    if "hardneg_lift" in t:
        t["hardneg_lift"] = t["hardneg_auprc"] / t["hardneg_base_rate"]
    return t


# ----------------------------------------------------------------------------------------------- SCT log
def sct_versions():
    c = duckdb.connect()
    q = f"""select C_ID_AFECTACIO id, try_cast(C_VERSIO as int) versio, try_cast(C_DATA_INICIAL_AFECT as timestamp) "start",
                   try_cast(C_DATA_INI as timestamp) ini, try_cast(C_DATA_FI as timestamp) fi, try_cast(pkIni as double) pki, try_cast(pkFi as double) pkf,
                   sen "dir", DESC_CAUSA "cause", D_TIPUS_AFECTACIO tipus, DESCRIPCIO descr, C_DESCRIPCIO cdescr, try_cast(C_NIVELL_AFECTACIO as int) "level",
                   C_ORIGEN origen, try_cast(F_TEMPS_AFECTACIO as double) temps, try_cast(F_LONG_AFECTACIO as double) llarg, try_cast(F_VERSIONS as int) nver
            from read_csv('{SCT}', header=true, encoding='latin-1', all_varchar=true)
            where via = 'AP-7' and greatest(try_cast(pkIni as double), try_cast(pkFi as double)) >= {PK0 - 1}
              and least(try_cast(pkIni as double), try_cast(pkFi as double)) <= {PK0 + P + 1}
              and try_cast(C_DATA_INI as timestamp) < '2025-10-02' and try_cast(C_DATA_FI as timestamp) > '2024-04-03'"""
    v = c.execute(q).df(); v["lo"], v["hi"] = v[["pki", "pkf"]].min(axis=1), v[["pki", "pkf"]].max(axis=1)
    return v


def link_sct(inc, v, dirmap, tol_km=2.0, tol_min=30):
    """For each incident, the SCT affectation versions in the same direction whose pk span lies within tol_km of the
    incident span and whose validity interval overlaps [first stamp - tol_min, last stamp + tol_min]."""
    out = []
    vv = v[v["dir"].isin(dirmap)].copy(); vv["s"] = vv["dir"].map(dirmap).astype(int)
    for r in inc.itertuples(index=False):
        a, z = r.tmin - pd.Timedelta(minutes=tol_min), r.tmax + pd.Timedelta(minutes=tol_min)
        h = vv[(vv["s"] == r.sen) & (vv["hi"] >= r.pkmin - tol_km) & (vv["lo"] <= r.pkmax + tol_km) & (vv["ini"] <= z) & (vv["fi"] >= a)]
        out.append(h.assign(ym=r.ym, incident_id=r.incident_id))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


SEVERITY = {"Carretera tallada": 5, "Cua en moviment": 4, "Transit lent": 3, "Transit pesat": 2, "Transit fluid": 1}


def all_incidents(with_sct=True):
    inc = pd.concat([incidents(m) for m in MS], ignore_index=True)
    for m in MS:                                                           # label footprint of each incident
        b = month(m, obs=False, hat=False); g = b[b["incident_id"] >= 0].groupby("incident_id")["dat"]
        sel = inc["ym"] == m; i = inc.loc[sel, "incident_id"]
        inc.loc[sel, "n_pos_cells"] = i.map(g.size()).to_numpy(); inc.loc[sel, "label_span_min"] = i.map((g.max() - g.min()) / pd.Timedelta(minutes=1)).to_numpy()
    inc["posts"] = inc["pkmax"] - inc["pkmin"] + 1; inc["stamp_span_min"] = (inc["tmax"] - inc["tmin"]) / pd.Timedelta(minutes=1)
    inc["weekend"] = inc["tmin"].dt.dayofweek >= 5
    inc["band"] = pd.cut(inc["tmin"].dt.hour, [-1, 5, 9, 15, 19, 23], labels=["night 0-6", "morning peak 6-10", "midday 10-16", "afternoon peak 16-20", "evening 20-24"])
    if not with_sct:
        return inc, None, None
    v = sct_versions(); best = None
    for dm in ({"Sud": 0, "Nord": 1}, {"Sud": 1, "Nord": 0}):
        L = link_sct(inc, v, dm); rate = L[["ym", "incident_id"]].drop_duplicates().shape[0] / len(inc)
        log(f"direction map {dm}: {rate:.1%} incidents linked")
        if best is None or rate > best[1]:
            best = (dm, rate, L)
    dm, rate, L = best
    L["is_acc"] = L["cause"].fillna("").str.contains("Accident", case=False); L["sev"] = L["descr"].map(SEVERITY)
    L["closure"] = L["cdescr"].fillna("").str.contains("tallada"); L["restricted"] = L["cdescr"].fillna("").str.contains("restringida")
    # cause, severity, lane state and source come from the linked ACCIDENT records only; the other linked records are
    # mostly the congestion ("Circulacio") record SCT opens for the queue the crash creates, flagged separately.
    L["is_cong"] = L["cause"].fillna("").str.contains("Circulacio")
    agg = L.groupby(["ym", "incident_id"]).agg(sct_records=("id", "nunique"), sct_versions=("versio", "size"), any_accident=("is_acc", "any"),
                                               congestion_record=("is_cong", "any")).reset_index()
    acc = L[L["is_acc"]].groupby(["ym", "incident_id"]).agg(accident_records=("id", "nunique"), worst_descr_level=("sev", "max"),
                                                            carriageway_closed=("closure", "any"), carriageway_restricted=("restricted", "any"),
                                                            origin_accident=("origen", lambda x: x.value_counts().index[0])).reset_index()
    inc = inc.merge(agg, on=["ym", "incident_id"], how="left").merge(acc, on=["ym", "incident_id"], how="left")
    return inc, (dm, rate), v


# ----------------------------------------------------------------------------------------------- Table S1 dataset construction
def part_data():
    log("S1 dataset")
    st = load_raw_stamps(TRAIN_START, "2025-10-01"); raw = pd.read_parquet(DATA_DIR / "crash_stamps_raw.parquet")
    man = next(iter(sorted(DATA_DIR.glob("*manifest*.json"))), None); man = json.load(open(man)) if man else {}
    c = duckdb.connect()
    imp = c.execute(f"""select substr(dat, 1, 7) ym, count(*) n, avg(try_cast(speed_imputation as double)) speed_imp, avg(try_cast(intensity_imputation as double)) int_imp,
                               sum(try_cast(ACCIDENT as int)) pos
                        from read_csv('{CSV}', delim=';', header=true, all_varchar=true) group by 1 order by 1""").df()
    rows = []
    for m in MS:
        b = month(m, obs=False, hat=False); s = st[(st["dat"] >= START[m]) & (st["dat"] < END[m])]; inc = incidents(m)
        rows.append(dict(month=m, segment_intervals=len(b), stamp_rows_in_file=int(((raw["dat"].astype(str) >= str(START[m])) & (raw["dat"].astype(str) < str(END[m]))).sum()),
                         stamps_distinct=len(s), stamp_events=s.groupby(["sen", "dat"]).ngroups, incidents=len(inc),
                         positive_cells=int(b["ACCIDENT"].sum()), positive_share=b["ACCIDENT"].mean(), positives_without_incident=int(((b["ACCIDENT"] == 1) & (b["incident_id"] < 0)).sum())))
    t = pd.DataFrame(rows); t.loc[len(t)] = dict(month="May-Sep", **{k: t[k].sum() for k in t.columns if k not in ("month", "positive_share")}, positive_share=t["positive_share"].mean())
    t.to_csv(OUT / "tableS1_dataset_counts.csv", index=False); imp.to_csv(OUT / "tableS1_imputation_by_month.csv", index=False)
    # check: the +-15-min widening of the stamps gives the label exactly
    chk = []
    for m in MS:
        b = month(m, obs=False, hat=False); g = stamp_grid(m, 3, 3).reshape(-1)[grid_index(b)]
        chk.append(dict(month=m, label_cells=int(b["ACCIDENT"].sum()), stamps_widened_15=int(g.sum()), agree=float((g == (b["ACCIDENT"].to_numpy() == 1)).mean())))
    chk = pd.DataFrame(chk); chk.to_csv(OUT / "tableS1_label_rebuild_check.csv", index=False)
    inc, link, v = all_incidents()
    acc = v[v["cause"].fillna("").str.contains("Accident")]
    per = []
    for m in MS:
        a = acc[(acc["start"] >= START[m]) & (acc["start"] < END[m]) & (acc["hi"] >= PK0) & (acc["lo"] <= PK0 + P - 1)]
        i = inc[inc["ym"] == m]
        per.append(dict(month=m, sct_accident_affectations=a["id"].nunique(), sct_accident_both_or_unknown_dir=a.loc[~a["dir"].isin(["Nord", "Sud"]), "id"].nunique(),
                        incidents=len(i), incidents_linked_to_sct=int(i["sct_records"].notna().sum()), incidents_linked_to_sct_accident=int(i["any_accident"].fillna(False).sum())))
    per = pd.DataFrame(per); per.to_csv(OUT / "tableS1_sct_linkage.csv", index=False)
    md("tableS1_dataset", "Table S1. Dataset construction: counts at each step, imputation, link to the SCT affectation log", [
        ("Counts per test month", t), ("Label rebuilt from the raw stamps widened by +-15 min (must agree 100 %)", chk),
        ("Imputed traffic share by month (whole file)", imp), ("Link between the incidents and the SCT affectation log", per)],
        f"Label manifest: {json.dumps(man)[:1500]}\n\nDirection coding of the SCT log that links best: {link[0]} ({link[1]:.1%} of incidents linked).")


# ----------------------------------------------------------------------------------------------- Table S3 incident characteristics
def part_incidents():
    log("S3 incidents")
    inc, link, v = all_incidents(); inc.to_csv(OUT / "tableS3_incidents_may_sep.csv", index=False)
    num = {"logged duration (h)": "duration", "logged queue length (km)": "length", "posts stamped": "posts", "stamps (log updates)": "n_stamps",
           "label span (min)": "label_span_min", "positive cells": "n_pos_cells", "SCT versions": "sct_versions"}
    a = pd.DataFrame([dict(attribute=k, n=int(inc[c].notna().sum()), median=inc[c].median(), q25=inc[c].quantile(.25), q75=inc[c].quantile(.75), max=inc[c].max()) for k, c in num.items()])
    cat = []
    lvl = {1: "1 free flow", 2: "2 dense traffic", 3: "3 slow traffic", 4: "4 moving queue", 5: "5 road closed"}
    for name, ser in (("logged affectation level (max)", inc["level"].map(lvl)), ("worst description in the accident record", inc["worst_descr_level"].map(lvl)),
                      ("carriageway closed at some point (accident record)", inc["carriageway_closed"]),
                      ("carriageway restricted (lanes) at some point (accident record)", inc["carriageway_restricted"]),
                      ("direction (0/1)", inc["sen"]), ("weekend", inc["weekend"]), ("time of day", inc["band"]), ("linked to an SCT accident record", inc["any_accident"]),
                      ("SCT also opened a congestion (Circulacio) record", inc["congestion_record"]),
                      ("first reported by (accident record)", inc["origin_accident"]), ("month", inc["ym"])):
        vc = ser.astype(str).replace("nan", "not linked").value_counts()
        cat += [dict(attribute=name, value=k, incidents=int(n), share=n / len(inc)) for k, n in vc.items()]
    cat = pd.DataFrame(cat); a.to_csv(OUT / "tableS3_incident_numeric.csv", index=False); cat.to_csv(OUT / "tableS3_incident_categories.csv", index=False)
    # crash affectations in the SCT log (AP-7 pk 120-219, May-Sep) that produced no stamp in the data
    acc = v[v["cause"].fillna("").str.contains("Accident") & (v["start"] >= START[MS[0]]) & (v["start"] < END[MS[-1]]) & (v["hi"] >= PK0) & (v["lo"] <= PK0 + P - 1)]
    linked = set(link_sct(inc, v, link[0])["id"])
    miss = acc[~acc["id"].isin(linked)].sort_values("versio").groupby("id").agg(start=("start", "first"), dir=("dir", "first"), lo=("lo", "min"), hi=("hi", "max"),
                                                                                level=("level", "max"), temps_h=("temps", "max"), descr=("descr", "first")).reset_index()
    miss.to_csv(OUT / "tableS3_sct_accidents_without_stamp.csv", index=False)
    mm = pd.DataFrame([dict(sct_accident_affectations=acc["id"].nunique(), linked_to_an_incident=acc["id"].isin(linked).groupby(acc["id"]).any().sum(),
                            not_in_label=len(miss), of_which_both_or_unknown_direction=int((~miss["dir"].isin(["Nord", "Sud"])).sum()),
                            median_duration_h_not_in_label=miss["temps_h"].median())])
    md("tableS3_incidents", "Table S3. Characteristics of the crash-affectation incidents in the five test months", [
        ("Numeric attributes (all incidents, May-Sep 2025)", a), ("Categorical attributes", cat), ("SCT crash affectations that never reached the label", mm)],
        f"{len(inc)} incidents. Logged fields come from the stamps (level, duration, length); cause, description, lane state and reporting source from the SCT affectation "
        f"log linked by direction, kilometre span (+-2 km) and time (+-30 min); severity, lane state and reporting source are read from the linked "
        f"accident records only. The SCT log records no injuries, vehicle counts or vehicle types. "
        f"{link[1]:.1%} of incidents link to at least one SCT record (direction coding {link[0]}).")


# ----------------------------------------------------------------------------------------------- Table S4 positives relative to onset
def part_positives():
    log("S4 positives vs onset")
    rows = []
    for m in MS:
        b = month(m, obs=False, hat=False); inc = incidents(m).set_index("incident_id"); p = b[b["incident_id"] >= 0]
        rel = (p["dat"].to_numpy() - inc.loc[p["incident_id"], "tmin"].to_numpy()) / np.timedelta64(1, "m")
        rows.append(dict(month=m, positives=len(p), before_first_stamp=(rel < 0).mean(), at_first_stamp=(rel == 0).mean(), after_first_stamp=(rel > 0).mean(),
                         after_30min=(rel > 30).mean(), after_60min=(rel > 60).mean(), median_min_after_onset=np.median(rel)))
    t = pd.DataFrame(rows); s = t[["positives"]].sum().to_dict()
    w = {c: np.average(t[c], weights=t["positives"]) for c in t.columns if c not in ("month", "positives")}
    t.loc[len(t)] = dict(month="May-Sep", **s, **w); t.to_csv(OUT / "tableS4_positives_vs_onset.csv", index=False)
    md("tableS4_positives", "Table S4. When the positive cells occur relative to the incident's first logged stamp", [("Share of positive cells", t)],
       "Onset = the incident's first logged stamp (registration time, not the collision time). Cells before it exist only through the -15 min widening.")


# ----------------------------------------------------------------------------------------------- Tables S7 and S6a: regimes and hard negatives
def near_stamps(m, dt_steps=24, dq=3):
    g = stamp_grid(m, 0, 0); n = np.zeros_like(g)
    T = g.shape[0]; idx = np.argwhere(g)
    for t, s, q in idx:
        n[max(t - dt_steps, 0):min(t + dt_steps, T - 1) + 1, s, max(q - dq, 0):min(q + dq, P - 1) + 1] = True
    return n


def part_regimes():
    log("S7 regimes")
    rows = []
    for m in MS:
        b = month(m, hat=False); r = b["v_ratio"]; y = b["ACCIDENT"] == 1
        reg = np.select([r.isna(), r > .85, r >= .70], ["no valid speed", "free flow (v > 0.85 vff)", "dense (0.70-0.85 vff)"], "congested (v < 0.70 vff)")
        for k in np.unique(reg):
            i = reg == k; rows.append(dict(ym=m, regime=k, cells=int(i.sum()), positives=int((i & y).sum())))
    t = pd.DataFrame(rows).groupby("regime")[["cells", "positives"]].sum().reset_index()
    t["share_of_positives"] = t["positives"] / t["positives"].sum(); t["share_of_cells"] = t["cells"] / t["cells"].sum(); t["positive_rate_in_regime"] = t["positives"] / t["cells"]
    t.to_csv(OUT / "tableS7_regimes.csv", index=False)
    md("tableS7_regimes", "Table S7. Is the label a congestion label? Positives by observed traffic regime (May-Sep pooled)", [("Observed regime of each cell", t)],
       "vff = static free-flow speed of the segment. If the label were a congestion label, most positives would be congested and most congested cells positive.")


def part_hardneg():
    log("S6a hard negatives")
    arms = ["proposed", "hotspot_C10", "pasttraffic_E7", "covariates_E10", "observed_E11", "union"]
    rows, cnt = [], []
    for m in MS:
        b = month(m, hat=False); y = (b["ACCIDENT"] == 1).to_numpy(); near = near_stamps(m).reshape(-1)[grid_index(b)]
        v = b["obs_speed"].to_numpy(); how = (b["dat"].dt.dayofweek * 24 + b["dat"].dt.hour).to_numpy()
        g = b.assign(how=how).groupby(["s", "q", "how"])["obs_speed"]; z = ((b["obs_speed"] - g.transform("mean")) / g.transform("std")).to_numpy()
        defs = {"(i) speed < 0.70 x free-flow": v < .70 * b["vff"].to_numpy(), "(ii) speed z-score < -1.5 (segment x hour of week)": z < -1.5, "(iii) speed < 60 km/h": v < 60}
        for dn, cond in defs.items():
            hn = cond & ~near & ~y & np.isfinite(v); other = ~y & ~hn
            cnt.append(dict(ym=m, definition=dn, hard_negatives=int(hn.sum()), positives=int(y.sum()), positives_meeting_definition=float(cond[y].mean())))
            for a in arms:
                if "p_" + a not in b:
                    continue
                p = b["p_" + a].to_numpy(); pc = pd.Series(p).rank(pct=True).to_numpy(); sub = y | hn
                r = dict(ym=m, definition=dn, arm=a, hardneg_base_rate=y.sum() / sub.sum(), hardneg_auprc=AP(y[sub], p[sub]), hardneg_auroc=AUC(y[sub], p[sub]),
                         pct_positive=pc[y].mean(), pct_hardneg=pc[hn].mean(), pct_other_neg=pc[other].mean())
                for c in COV:
                    f = flags(p, c); r |= {f"flag{int(c*100)}_positive": f[y].mean(), f"flag{int(c*100)}_hardneg": f[hn].mean(), f"flag{int(c*100)}_other_neg": f[other].mean()}
                r["hardneg_lift"] = r["hardneg_auprc"] / r["hardneg_base_rate"]; rows.append(r)
    t = mean_over_months(rows, ["definition", "arm"]); c = mean_over_months(cnt, ["definition"])
    t.to_csv(OUT / "tableS6a_hard_negatives.csv", index=False); c.to_csv(OUT / "tableS6a_hard_negative_counts.csv", index=False)
    md("tableS6a_hard_negatives", "Table S6a. crash-affected cells against congested cells without any logged crash", [
        ("Hard negatives per definition (mean per month)", c), ("Scores and flags (mean of the monthly values; lift = mean AUPRC / mean base rate)", t)],
        "Hard negatives: congested cells (three definitions, observed traffic) more than 2 h and 3 km (same direction) from any logged stamp. "
        "hardneg_auprc/auroc: positives against hard negatives only. pct_*: mean percentile of the score within the month. flagX_*: share of the group in the month's top X %.")


# ----------------------------------------------------------------------------------------------- Table S6b: instabilities before crash vs recurrent congestion
FEAT = {"v/vff": "v_ratio", "speed std (4 intervals)": "obs_speed_std4", "sudden-deceleration indicator": "obs_decel_shock", "flow per lane": "obs_vol_per_lane",
        "flow / capacity": "obs_q_over_cap", "heavy-vehicle share": "obs_hv_frac", "max spatial speed drop": "obs_spatial_drop_max",
        "upstream shock": "obs_shock_up", "downstream shock": "obs_shock_dn"}




def part_precursors():
    log("S6b precursors: crash onsets vs congestion onsets")
    ev = []
    rng = np.random.default_rng(0)
    for m in MS:
        b = month(m); T = int((END[m] - START[m]) // STEP); gi = grid_index(b)
        cube = {k: np.full(T * 2 * P, np.nan, np.float32) for k in FEAT.values()}
        for k in cube:
            cube[k][gi] = b[k].to_numpy(np.float32); cube[k] = cube[k].reshape(T, 2, P)
        hats = {k: np.full(T * 2 * P, np.nan, np.float32) for k in ["hat_speed", "hat_speed_std4", "hat_p_decel", "hat_p_cong60", "hat_vol_per_lane", "hat_hv_frac", "pct"]}
        for k in hats:
            hats[k][gi] = b[k].to_numpy(np.float32); hats[k] = hats[k].reshape(T, 2, P)
        vff = np.full(T * 2 * P, np.nan, np.float32); vff[gi] = b["vff"].to_numpy(); vff = vff.reshape(T, 2, P)
        near = near_stamps(m); vr = cube["v_ratio"]
        # crash onsets: first stamp of each incident, at the stamped post with the lowest speed over the first 15 min
        for r in incidents(m).itertuples(index=False):
            t0 = int((r.tmin - START[m]) // STEP)
            if t0 < 12 or t0 + 3 >= T:
                continue
            qs = np.arange(max(r.pk0_min - PK0, 0), min(r.pk0_max - PK0, P - 1) + 1)
            if not len(qs):
                continue
            q = qs[np.nanargmin(np.nan_to_num(np.nanmean(vr[t0:t0 + 3, r.sen, qs], axis=0), nan=9))]
            ev.append(dict(kind="crash", ym=m, s=r.sen, q=q, t=t0))
        # recurrent congestion onsets far from any stamp: v/vff >= 0.70 for 30 min, then < 0.70 for 15 min
        ok = (np.lib.stride_tricks.sliding_window_view(np.nan_to_num(vr, nan=0) >= .70, 6, axis=0)[:-3].all(-1)
              & np.lib.stride_tricks.sliding_window_view(np.nan_to_num(vr, nan=9) < .70, 3, axis=0)[6:].all(-1))
        tt, ss, qq = np.nonzero(ok); tt = tt + 6
        keep = ~near[tt, ss, qq] & (tt >= 12); tt, ss, qq = tt[keep], ss[keep], qq[keep]
        pick = rng.choice(len(tt), min(len(tt), 1500), replace=False) if len(tt) else []
        ev += [dict(kind="congestion, no crash", ym=m, s=ss[i], q=qq[i], t=tt[i]) for i in pick]
        for e in ev:
            if e["ym"] != m or "done" in e:
                continue
            s, q, t = e["s"], e["q"], e["t"]
            for k, c in FEAT.items():
                x = cube[c][t - 12:t - 3, s, q]; e[f"{k} | -60..-15 min"] = np.nanmean(x) if c not in ("obs_decel_shock", "obs_spatial_drop_max") else np.nanmax(x)
                y = cube[c][t - 3:t + 3, s, q]; e[f"{k} | -15..+15 min"] = np.nanmean(y) if c not in ("obs_decel_shock", "obs_spatial_drop_max") else np.nanmax(y)
            e["speed change -60..-15 (v/vff)"] = np.nanmean(vr[t - 6:t - 3, s, q]) - np.nanmean(vr[t - 12:t - 9, s, q])
            e["72-h forecast: speed / vff"] = hats["hat_speed"][t, s, q] / vff[t, s, q]
            for k in ["hat_speed_std4", "hat_p_decel", "hat_p_cong60", "hat_vol_per_lane", "hat_hv_frac"]:
                e[f"72-h forecast: {k[4:]}"] = hats[k][t, s, q]
            e["map score percentile at onset"] = hats["pct"][t, s, q]; e["done"] = 1
    d = pd.DataFrame(ev).drop(columns="done"); d.to_csv(OUT / "tableS6b_precursor_events.csv", index=False)
    rows = []
    for c in [c for c in d.columns if c not in ("kind", "ym", "s", "q", "t")]:
        a, z = d.loc[d["kind"] == "crash", c].dropna(), d.loc[d["kind"] != "crash", c].dropna()
        if len(a) < 10 or len(z) < 10:
            continue
        u = mannwhitneyu(a, z); rows.append(dict(feature=c, crash_n=len(a), crash_median=a.median(), crash_q25=a.quantile(.25), crash_q75=a.quantile(.75),
                                                 congestion_n=len(z), congestion_median=z.median(), auroc_crash_vs_congestion=u.statistic / (len(a) * len(z)), p_value=u.pvalue))
    t = pd.DataFrame(rows).sort_values("auroc_crash_vs_congestion", key=lambda x: -abs(x - .5)); t.to_csv(OUT / "tableS6b_precursors.csv", index=False)
    md("tableS6b_precursors", "Table S6b. which traffic conditions precede a crash-affected state and which precede recurrent congestion without a crash", [
        ("Observed traffic before the onset, and the 72-h forecast at the onset", t)],
        "Crash onset: the incident's first logged stamp, at the stamped post with the lowest speed in the next 15 min. Congestion onset: a cell whose "
        "speed stays >= 0.70 vff for 30 min and then < 0.70 vff for 15 min, more than 2 h and 3 km from any stamp (up to 1,500 per month, random). "
        "-60..-15 min excludes the 15 min before the logged stamp, when the crash may already have happened (registration lag). "
        "auroc_crash_vs_congestion: probability that a crash onset has a higher value than a congestion onset (0.5 = no difference).")


# ----------------------------------------------------------------------------------------------- Table S8 performance by extent and duration, Table B.3 timing
def incident_detection(inc):
    """Per incident: detected at each coverage, share of its positive cells flagged, max score percentile, first flag relative to onset."""
    rows = []
    for m in MS:
        b = month(m, obs=False, hat=False); p = b["p_proposed"].to_numpy(); pc = b["pct"].to_numpy(); F = {c: flags(p, c) for c in COV}
        gi = grid_index(b); T = int((END[m] - START[m]) // STEP); dense = {c: np.zeros(T * 2 * P, bool) for c in COV}
        for c in COV:
            dense[c][gi] = F[c]; dense[c] = dense[c].reshape(T, 2, P)
        bg = {c: F[c].mean() for c in COV}
        pos = b[b["incident_id"] >= 0]; grp = pos.groupby("incident_id").indices
        for r in inc[inc["ym"] == m].itertuples(index=False):
            i = pos.index[grp[r.incident_id]]; rel = ((b.loc[i, "dat"] - r.tmin) / pd.Timedelta(minutes=1)).to_numpy()
            o = dict(ym=m, incident_id=r.incident_id, max_pct=pc[i].max(), mean_pct=pc[i].mean())
            t0 = int((r.tmin - START[m]) // STEP); qa, qz = max(r.pkmin - 2 - PK0, 0), min(r.pkmax + 2 - PK0, P - 1)
            for c in COV:
                f = F[c][i]; k = int(c * 100)
                o[f"det{k}"] = bool(f.any()); o[f"recall{k}"] = f.mean(); o[f"first_flag_min{k}"] = rel[f].min() if f.any() else np.nan
                for ph, sel in (("before", rel < 0), ("0-30", (rel >= 0) & (rel <= 30)), ("30-60", (rel > 30) & (rel <= 60)), ("60+", rel > 60)):
                    o[f"recall{k}_{ph}"] = f[sel].mean() if sel.any() else np.nan
                w = dense[c][max(t0 - 12, 0):t0, r.sen, qa:qz + 1]                   # 60 min before onset, posts +-2 km, any cell
                o[f"pre60_flag_share{k}"] = w.mean() if w.size else np.nan; o[f"pre60_lift{k}"] = o[f"pre60_flag_share{k}"] / bg[c]
            rows.append(o)
    return inc.merge(pd.DataFrame(rows), on=["ym", "incident_id"])


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    r = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1); return np.quantile(r, .025), np.quantile(r, .975)


def part_extent():
    log("S8 extent and duration")
    inc, _, _ = all_incidents(with_sct=False); d = incident_detection(inc); d.to_csv(OUT / "tableS8_incident_detection.csv", index=False)
    rows = []
    for name, col in (("logged duration (h)", "duration"), ("logged queue length (km)", "length"), ("label span (min)", "label_span_min"),
                      ("positive cells", "n_pos_cells"), ("posts stamped", "posts")):
        x = d[col].rank(method="first"); ter = pd.qcut(x, 3, labels=["short / small", "middle", "long / large"])
        for tname in ter.cat.categories:
            g = d[ter == tname]; o = dict(split=name, tercile=tname, incidents=len(g), range=f"{g[col].min():.3g}-{g[col].max():.3g}", positive_cells=int(g["n_pos_cells"].sum()),
                                          median_max_pct=g["max_pct"].median())
            for c in COV:
                k = int(c * 100); lo, hi = boot_ci(g[f"det{k}"]); o |= {f"detected{k}": g[f"det{k}"].mean(), f"det{k}_ci": f"[{lo:.2f}, {hi:.2f}]", f"cell_recall{k}": g[f"recall{k}"].mean()}
            # stratum AUPRC: this tercile's positive cells against all negatives, per month, averaged with weights = positives
            ap, w = [], []
            for m in MS:
                b = month(m, obs=False, hat=False); ids = set(g.loc[g["ym"] == m, "incident_id"])
                if not ids:
                    continue
                y = b["incident_id"].isin(ids).to_numpy(); keep = y | (b["ACCIDENT"].to_numpy() == 0)
                ap.append(AP(y[keep], b["p_proposed"].to_numpy()[keep]) / y[keep].mean()); w.append(y.sum())
            o["stratum_lift_auprc_over_base"] = np.average(ap, weights=w); rows.append(o)
        rho = spearmanr(d[col], d["max_pct"], nan_policy="omit"); rows.append(dict(split=name, tercile=f"Spearman rho(extent, max score pct) = {rho.statistic:.2f}, p = {rho.pvalue:.3g}"))
    t = pd.DataFrame(rows); t.to_csv(OUT / "tableS8_extent_duration.csv", index=False)
    md("tableS8_extent", "Table S8. Detection of the proposed map by the extent and duration of the crash impact", [("Terciles over all incidents of May-Sep 2025", t)],
       "detectedX: share of incidents with at least one positive cell in the month's top X % (incident bootstrap 95 % CI). cell_recallX: mean share of an "
       "incident's positive cells flagged. stratum_lift: AUPRC of the tercile's cells against all negatives divided by its base rate (mean over months).")
    return d


def part_timing():
    log("B.3 timing")
    p = OUT / "tableS8_incident_detection.csv"
    d = pd.read_csv(p, parse_dates=["tmin", "tmax"]) if p.exists() else part_extent()
    rows = []
    for c in COV:
        k = int(c * 100); det = d[d[f"det{k}"]]
        rows.append(dict(coverage=f"top {k} %", incidents=len(d), detected=len(det), share_detected=len(det) / len(d),
                         first_flag_median_min=det[f"first_flag_min{k}"].median(), first_flag_q25=det[f"first_flag_min{k}"].quantile(.25), first_flag_q75=det[f"first_flag_min{k}"].quantile(.75),
                         first_flag_before_onset=(det[f"first_flag_min{k}"] < 0).mean(), median_share_cells_flagged=det[f"recall{k}"].median(),
                         recall_before_onset=d[f"recall{k}_before"].mean(), recall_0_30=d[f"recall{k}_0-30"].mean(), recall_30_60=d[f"recall{k}_30-60"].mean(), recall_60plus=d[f"recall{k}_60+"].mean(),
                         pre60_flag_share=d[f"pre60_flag_share{k}"].mean(), pre60_lift_over_month=d[f"pre60_lift{k}"].mean()))
    t = pd.DataFrame(rows); t.to_csv(OUT / "tableB3_timing.csv", index=False)
    md("tableB3_timing", "Table B.3. What incident-level detection captures: timing and share of each incident", [("Per coverage level (May-Sep 2025)", t)],
       "Onset = first logged stamp. first_flag: minutes from onset to the first flagged positive cell (negative = in the 15 min before the stamp). recall_*: "
       "share of positive cells flagged in each phase. pre60: share of ALL cells (labelled or not) flagged on the incident's posts +-2 km in the 60 min before "
       "onset, and its ratio to the month's coverage (1 = no more than anywhere else).")


# ----------------------------------------------------------------------------------------------- Table S5a label window
def part_window():
    log("S5a label window")
    rows = []
    variants = {"raw stamps (0)": (0, 0, None), "+-5 min": (1, 1, None), "+-10 min": (2, 2, None), "+-15 min (paper)": (3, 3, None), "+-30 min": (6, 6, None),
                "-15 min to logged duration (max 6 h)": (3, 0, lambda s: np.minimum(np.ceil(s["F_TEMPS_AFECTACIO"].fillna(0).to_numpy() * 12), 72).astype(np.int64))}
    for m in MS:
        b = month(m, obs=False, hat=False); gi = grid_index(b)
        for name, (bf, af, ex) in variants.items():
            y = stamp_grid(m, bf, af, ex).reshape(-1)[gi]
            for a in ("proposed", "observed_E11", "hotspot_C10"):
                p = b["p_" + a].to_numpy(); r = dict(ym=m, label=name, arm=a, positives=int(y.sum()), base_rate=y.mean(), auprc=AP(y, p), auroc=AUC(y, p))
                r["lift"] = r["auprc"] / r["base_rate"]; rows.append(r)
    t = mean_over_months(rows, ["label", "arm"]); t.to_csv(OUT / "tableS5a_label_window.csv", index=False)
    md("tableS5a_window", "Table S5a. Sensitivity of the scores to the label's time window (scoring only, models unchanged)", [("Mean over the five months", t)],
       "Each model was trained on the +-15-min label and is scored here against labels built from the same raw stamps with other windows.")


# ----------------------------------------------------------------------------------------------- Table S9 merging rule
def part_merging():
    log("S9 merging")
    rows = []
    for m in MS:
        b = month(m, obs=False, hat=False); gi = grid_index(b); T = int((END[m] - START[m]) // STEP); s = stamps_in(m, margin_h=0)
        s = s[(s["dat"] >= START[m]) & (s["dat"] < END[m])]
        F = {}
        for c in COV:
            g = np.zeros(T * 2 * P, bool); g[gi] = flags(b["p_proposed"].to_numpy(), c); F[c] = g.reshape(T, 2, P)
        for gap in (30, 60, 120, 240):
            for tol in (0, 1, 2, 3):
                inc = build_incidents(s, merge_hours=gap / 60, pk_tol=tol); det = {c: 0 for c in COV}
                for r in inc.itertuples(index=False):
                    mine = s[(s["sen"] == r.sen) & (s["pk"] >= r.pkmin) & (s["pk"] <= r.pkmax) & (s["dat"] >= r.tmin) & (s["dat"] <= r.tmax)]
                    for c in COV:
                        det[c] += any(F[c][max(t - 3, 0):min(t + 3, T - 1) + 1, sn, q].any() for t, sn, q in zip(mine["t"], mine["sen"], mine["q"]))
                rows.append(dict(ym=m, max_gap_min=gap, pk_tolerance_km=tol, incidents=len(inc), **{f"detected{int(c*100)}": det[c] / max(len(inc), 1) for c in COV}))
    d = pd.DataFrame(rows); t = d.groupby(["max_gap_min", "pk_tolerance_km"]).agg(incidents=("incidents", "sum"), **{f"detected{int(c*100)}": (f"detected{int(c*100)}", "mean") for c in COV}).reset_index()
    t.to_csv(OUT / "tableS9_merging.csv", index=False)
    md("tableS9_merging", "Table S9. Incident counts and incident detection under other merging rules (proposed map, May-Sep 2025)", [("Rule grid", t)],
       "Paper rule: same direction, kilometre spans within 2 km, next stamp within 2 h of the incident's latest stamp (120 min, 2 km). detectedX: share of "
       "incidents with a flagged cell within +-15 min of one of its stamps, in the month's top X %.")


# ----------------------------------------------------------------------------------------------- forecast vs observed
def part_forecast_vs_obs():
    log("forecast vs observed")
    rows, rel = [], []
    for m in MS:
        b = month(m); y = b["ACCIDENT"].to_numpy()
        for a in [*ARMS, "hotspot_C10"]:
            if "p_" + a in b:
                p = b["p_" + a].to_numpy(); rows.append(dict(ym=m, arm=a, auprc=AP(y, p), auroc=AUC(y, p), lift=AP(y, p) / y.mean()))
        o = dict(ym=m)
        for h, ob in (("hat_speed", "obs_speed"), ("hat_vol", "obs_vol"), ("hat_hv_frac", "obs_hv_frac"), ("hat_p_cong60", "obs_cong60"), ("hat_speed_std4", "obs_speed_std4"), ("hat_p_decel", "obs_decel_shock")):
            ok = np.isfinite(b[ob]); o[f"corr {h[4:]} forecast vs observed"] = np.corrcoef(b.loc[ok, h], b.loc[ok, ob])[0, 1]
            o[f"corr {h[4:]} on positives"] = np.corrcoef(b.loc[ok & (y == 1), h], b.loc[ok & (y == 1), ob])[0, 1]
        pf, po = b["p_proposed"].to_numpy(), b["p_observed_E11"].to_numpy(); o["spearman score forecast vs observed"] = spearmanr(pf, po).statistic
        for c in COV:
            a1, a2 = flags(pf, c), flags(po, c); k = int(c * 100)
            o[f"jaccard top{k}"] = (a1 & a2).sum() / (a1 | a2).sum(); o[f"positives flagged by both top{k}"] = (a1 & a2)[y == 1].mean()
            o[f"positives only forecast top{k}"] = (a1 & ~a2)[y == 1].mean(); o[f"positives only observed top{k}"] = (~a1 & a2)[y == 1].mean()
        sp = b["obs_speed"].to_numpy(); hs = b["hat_speed"].to_numpy()                               # where does each map put its flags?
        for c in (0.05,):
            for nm, p in (("forecast", pf), ("observed", po)):
                f = flags(p, c); o[f"{nm} top5: median observed v/vff of flagged"] = np.nanmedian(b["v_ratio"].to_numpy()[f])
                o[f"{nm} top5: share flagged with observed v < 0.70 vff"] = np.nanmean(b["v_ratio"].to_numpy()[f] < .70)
        o["positives: median observed v/vff"] = np.nanmedian(b["v_ratio"].to_numpy()[y == 1]); o["positives: median forecast v/vff"] = np.nanmedian(hs[y == 1] / b["vff"].to_numpy()[y == 1])
        o["positives: median observed minus forecast speed (km/h)"] = np.nanmedian(sp[y == 1] - hs[y == 1]); o["all cells: median observed minus forecast speed"] = np.nanmedian(sp - hs)
        rel.append(o)
    t = mean_over_months(rows, ["arm"]); r = pd.DataFrame(rel).drop(columns="ym").mean().rename("mean over months").reset_index().rename(columns={"index": "quantity"})
    t.to_csv(OUT / "forecast_vs_observed_arms.csv", index=False); r.to_csv(OUT / "forecast_vs_observed_relation.csv", index=False)
    md("forecast_vs_observed", "Forecast traffic against observed traffic", [
        ("AUPRC / AUROC / lift, mean of the five months (no bootstrap; CIs in Table 2)", t), ("How the two inputs and the two maps relate", r)],
        "observed_E11 reads the traffic actually measured in the target interval (a real-time reference, not available 72 h ahead). union reads forecast, "
        "observed and their difference. pasttraffic_E7 reads the traffic observed >= 72 h before.")


# ----------------------------------------------------------------------------------------------- Tables S7a/S7b congestion maps used as crash scores
def recurrent_congestion(m):
    """Past-only recurrent congestion per direction x post x hour of week, from the observed traffic before the test
    month: share of observed 5-min intervals with speed < 0.70 x free flow, and the mean speed deficit 1 - v/vff."""
    z = R / "cache" / str(m)
    k = pd.read_parquet(z / "keys.parquet", columns=["dat", "block_id", "t_ix", "s_ix", "p_ix"])
    te = k[k["block_id"] == -1].reset_index(drop=True); t0 = int(te["t_ix"].min()); d0 = te.loc[te["t_ix"] == t0, "dat"].iloc[0]
    smp = k.sample(200_000, random_state=0)
    assert ((smp["dat"] - d0) // STEP == smp["t_ix"] - t0).all(), "cache time grid is not regular"
    del k, smp
    cols = [str(c) for c in np.load(z / "t.npz")["cols"]]
    vff = np.asarray(np.load(z / "X.npy", mmap_mode="r")[t0])[:, :, cols.index("v_ff_static")].astype(np.float32)       # (2, P)
    sp = np.asarray(np.load(z / "Y.npy", mmap_mode="r")[:t0, :, :, 0], dtype=np.float32)
    ok = np.asarray(np.load(z / "M.npy", mmap_mode="r")[:t0, :, :, 0]).astype(bool) & np.isfinite(sp)
    tt = pd.DatetimeIndex(d0 + (np.arange(t0) - t0) * STEP); how = (tt.dayofweek * 24 + tt.hour).to_numpy()
    cong = (sp < 0.70 * vff[None]) & ok; defi = np.where(ok, 1 - sp / vff[None], 0.0)
    fr, de = np.full((168,) + vff.shape, np.nan, np.float32), np.full((168,) + vff.shape, np.nan, np.float32)
    for h in range(168):
        i = how == h; n = ok[i].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fr[h], de[h] = cong[i].sum(0) / n, defi[i].sum(0) / n
    return fr, de, te, (d0 - t0 * STEP)


def stratified_auroc(y, p, z, n=10):
    """AUROC of p within deciles of z, averaged with the deciles' positive counts as weights (0.5 = no ranking
    beyond z)."""
    q = pd.qcut(pd.Series(z).rank(method="first"), n, labels=False).to_numpy(); a, w = [], []
    for k in range(n):
        i = q == k; yy = y[i]
        if 0 < yy.sum() < yy.size:
            a.append(AUC(yy, p[i])); w.append(yy.sum())
    return np.average(a, weights=w) if w else np.nan


def part_congestion_scores():
    log("S7a/b congestion maps as crash scores")
    rows, strat, info = [], [], []
    for m in MS:
        b = month(m); y = b["ACCIDENT"].to_numpy(); fr, de, te, origin = recurrent_congestion(m)
        assert len(te) == len(b) and np.array_equal(te["dat"].to_numpy(), b["dat"].to_numpy())
        hw = (b["dat"].dt.dayofweek * 24 + b["dat"].dt.hour).to_numpy(); si, pi = te["s_ix"].to_numpy(), te["p_ix"].to_numpy(); vff = b["vff"].to_numpy()
        info.append(dict(ym=m, history_from=str(origin.date()), history_to=str(START[m].date())))
        S = {"forecast 72 h: P(speed < 60 km/h)": b["hat_p_cong60"], "forecast 72 h: speed deficit 1 - v/vff": 1 - b["hat_speed"] / vff,
             "forecast 72 h: P(queue tail)": b["hat_p_qtail"], "forecast 72 h: P(sudden deceleration)": b["hat_p_decel"],
             "forecast 72 h: speed std (4 steps)": b["hat_speed_std4"],
             "recurrent (past only): share congested at post x hour of week": fr[hw, si, pi],
             "recurrent (past only): mean speed deficit at post x hour of week": de[hw, si, pi],
             "observed now (reference): speed deficit 1 - v/vff": 1 - b["v_ratio"], "observed now (reference): queue tail": b["obs_queue_tail"],
             "observed now (reference): sudden deceleration": b["obs_decel_shock"]}
        S.update({f"learned: {a}": b["p_" + a] for a in ("proposed", "hotspot_C10", "observed_E11", "union") if "p_" + a in b})
        for name, sc in S.items():
            sc = np.asarray(sc, float); sc = np.where(np.isfinite(sc), sc, np.nanmin(sc))          # missing = no evidence of congestion
            rows.append(dict(ym=m, score=name, auprc=AP(y, sc), auroc=AUC(y, sc), lift=AP(y, sc) / y.mean(),
                             top5_lift=y[sc >= np.quantile(sc, .95)].mean() / y.mean()))
        Z = {"forecast P(speed < 60 km/h)": S["forecast 72 h: P(speed < 60 km/h)"], "forecast speed deficit": S["forecast 72 h: speed deficit 1 - v/vff"], "recurrent share congested": S["recurrent (past only): share congested at post x hour of week"],
             "observed speed deficit": S["observed now (reference): speed deficit 1 - v/vff"]}
        for zn, z in Z.items():
            z = np.asarray(z, float); z = np.where(np.isfinite(z), z, np.nanmin(z))
            for a in ("proposed", "hotspot_C10", "observed_E11"):
                if "p_" + a in b:
                    strat.append(dict(ym=m, held_fixed=zn, arm=a, auroc_within_deciles=stratified_auroc(y, b["p_" + a].to_numpy(float), z)))
    t = mean_over_months(rows, ["score"]); s = mean_over_months(strat, ["held_fixed", "arm"])
    t.to_csv(OUT / "tableS7a_congestion_scores.csv", index=False); s.to_csv(OUT / "tableS7b_within_congestion_deciles.csv", index=False)
    md("tableS7a_congestion_scores", "Tables S7a/S7b. Does the map learn more than where congestion is? Congestion maps used directly as crash scores", [
        ("Each score ranks all segment-intervals of the month against the crash-affected label (mean of the months)", t),
        ("AUROC of the learned maps within deciles of a congestion score (0.5 = no ranking beyond that congestion measure)", s),
        ("History used for the recurrent-congestion score", pd.DataFrame(info))],
        "forecast 72 h: the GNN-GRU forecast that the proposed classifier reads. recurrent: the share of observed 5-min intervals before the test month "
        "with speed < 0.70 x free-flow speed at the same direction, post and hour of week (no information from the test month). observed now: the traffic "
        "measured in the target interval itself (a real-time reference, not available 72 h ahead). lift = AUPRC / base rate; top5_lift = precision among "
        "the month's top 5 % / base rate.")


# ----------------------------------------------------------------------------------------------- Table S2 traffic history in Stage 1
S1_VARIANTS = {"gnn_gru_t18": "proposed GNN-GRU (traffic history >= 72 h old)", "gnn_gru_t18_nolag": "same, traffic history removed",
               "gnn_gru_t18_lstm": "same, LSTM cell", "gnn_gru_t18_2m": "same, two training months only",
               "gnn_gru_saved": "GNN-GRU before the hyperparameter search"}


def part_stage1_history():
    log("S2 Stage-1 traffic history")
    reg, cls, crash = [], [], []
    for v, lab in S1_VARIANTS.items():
        for m in MS:
            f = (BASE / "gnn_gru" if v == "gnn_gru_saved" else R / "stage1" / v) / f"fold_{m}" / "done.json"
            if f.exists():
                for h in json.load(open(f))["stage1"]:
                    (reg if h["kind"] == "reg" else cls).append(dict(variant=lab, ym=m, head=h["head"], **{k: h.get(k) for k in ("r2", "rmse", "auroc", "auprc")}))
            for clf, d in (("MLP + focal", R / "stage2" / v / "mlp_focal"),):
                t = d / f"fold_{m}" / "test.parquet"
                if t.exists():
                    x = pd.read_parquet(t, columns=["ACCIDENT", "p"]); crash.append(dict(variant=lab, classifier=clf, ym=m, auprc=AP(x["ACCIDENT"], x["p"]), auroc=AUC(x["ACCIDENT"], x["p"])))
    heads = ["hat_speed", "hat_vol", "hat_hv_frac", "hat_q_over_cap", "hat_speed_std4", "hat_shock_up", "hat_speed_deficit_lim"]
    r = pd.DataFrame(reg); r = r[r["head"].isin(heads)]
    rt = r.pivot_table(index="head", columns="variant", values="r2", aggfunc="mean").reindex(heads).reset_index()
    re_ = r.pivot_table(index="head", columns="variant", values="rmse", aggfunc="mean").reindex(heads).reset_index()
    c = pd.DataFrame(cls); ct = c.pivot_table(index="head", columns="variant", values="auprc", aggfunc="mean").reset_index() if len(c) else pd.DataFrame()
    k = pd.DataFrame(crash); full = k.groupby(["variant", "classifier"])["ym"].transform("nunique") == len(MS)
    kt = k.groupby(["classifier", "variant"]).agg(months=("ym", "nunique"), auprc=("auprc", "mean"), auroc=("auroc", "mean")).reset_index()
    for frame, name in ((rt, "r2"), (re_, "rmse"), (ct, "cls_auprc"), (kt, "crash")):
        frame.to_csv(OUT / f"tableS2_stage1_{name}.csv", index=False)
    md("tableS2_stage1_history", "Table S2. What the >= 72-h-old traffic history adds to Stage 1 (test months; mean of the months available)", [
        ("Forecast R2 by target (higher is better)", rt), ("Forecast RMSE by target", re_), ("Binary forecast heads: AUPRC", ct),
        ("Crash-affected-state ranking with each forecaster (months = test months available)", kt)],
        "Traffic history = same-slot speed, volume, P(speed < 60) and speed variability 7 and 14 days earlier; trailing 28-day profiles of speed, volume, "
        "heavy-vehicle share, P(speed < 60), variability, deceleration and queue tail; corridor volume trend; availability flag. Every history window "
        "ends before the issuance of the 72-h map (day d-4, 23:55 for a target on day d). The variant without history drops these columns and "
        "keeps calendar, weather forecast, mobility and geometry.")


# ----------------------------------------------------------------------------------------------- Appendix D hyperparameters
def part_hparams():
    log("D.1 hyperparameters")
    rows = []
    c = json.load(open(R / "search_gnn_gru" / "configs" / "gnn_gru_t18.json"))
    space = {"hidden_size": "64-256, step 64", "num_layers": "{1, 2, 3}", "dropout_prob": "0.10-0.40 (log)", "learning_rate": "2e-5-1.2e-3 (log)", "weight_decay": "1e-5-1e-2 (log)",
             "pk_embed_dim": "{16, 32, 64}", "num_graph_layers": "{2, 3}", "target_weight_speed": "0.5-2.0", "target_weight_intensity": "1.0-4.0"}
    for k, v in c["params"].items():
        rows.append(dict(model="GNN-GRU (proposed Stage 1)", hyperparameter=k, search=space.get(k, ""), selected=v))
    rows.append(dict(model="GNN-GRU (proposed Stage 1)", hyperparameter="search", search="30 Optuna TPE trials (constant liar, 6 workers), MedianPruner(15, 30, 3, 7), objective = validation loss on block 4",
                     selected=f"trial {c['trial']}: val {c['best_val']}, best epoch {c['best_epoch']} of {c['epochs_run']}"))
    for f in sorted(R.glob("pilot_*.json")):
        d = json.load(open(f)); rows.append(dict(model=d["arch"], hyperparameter="window, learning rate", search="pilot: 4 settings, block 4 of the training data", selected=json.dumps(d["selected"])))
    for d in sorted((R / "stage2" / "gnn_gru_t18").iterdir()):
        sel = [json.load(open(d / f"fold_{m}" / "done.json")) for m in MS if (d / f"fold_{m}" / "done.json").exists()]
        if sel:
            rows.append(dict(model=f"{sel[0].get('paper_id', '')} {d.name}", hyperparameter="setting (Table D.3a tuned vs default, chosen on block 4)",
                             search="tuned (Table D.3a) or default", selected=", ".join(f"{s['test_ym']}: {s.get('selected')}" for s in sel), params=json.dumps(sel[-1].get("params"))[:200]))
    for d in sorted((R / "e2e").iterdir()):
        sel = [json.load(open(d / f"fold_{m}" / "done.json")) for m in MS if (d / f"fold_{m}" / "done.json").exists()]
        if sel:
            rows.append(dict(model=f"{sel[0].get('paper_id', '')} {d.name}", hyperparameter="learning rate", search=str(list(sel[0].get("validation", {}))),
                             selected=", ".join(f"{s['test_ym']}: {s.get('lr')}" for s in sel)))
    t = pd.DataFrame(rows); t.to_csv(OUT / "tableD_hyperparameters.csv", index=False)
    md("tableD_hyperparameters", "Appendix D. Selected hyperparameters, search ranges and training settings of every arm", [("All arms", t)])


PARTS = {"data": part_data, "incidents": part_incidents, "positives": part_positives, "regimes": part_regimes, "hardneg": part_hardneg,
         "precursors": part_precursors, "extent": part_extent, "timing": part_timing, "window": part_window, "merging": part_merging,
         "forecast_vs_obs": part_forecast_vs_obs, "congestion_scores": part_congestion_scores, "stage1_history": part_stage1_history, "hparams": part_hparams}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("parts", nargs="+"); a = ap.parse_args()
    todo = list(PARTS) if a.parts == ["all"] else a.parts
    for p in todo:
        t0 = time.time()
        try:
            PARTS[p]()
            log(f"DONE {p} ({time.time() - t0:.0f} s)")
        except Exception as e:                                   # one failing part must not stop the others
            import traceback; traceback.print_exc(); log(f"FAILED {p}: {e!r}")
