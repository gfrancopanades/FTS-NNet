#!/usr/bin/env python3
"""Redundancy and correlation among the classifier's inputs, and importance at the level of feature families (first pass;
importance_groups.py gives Tables S10a/S10b and Fig. 7).

Proposed system (GNN-GRU gnn_gru_t18 -> MLP + focal), June 2025, the five block models saved by stage2.py.
1. The June test matrix: the inputs stage2.py prepared (stage2_data/), rebuilt with stage2.prep if they were removed;
   check that the saved models reproduce the saved test scores.
2. Spearman correlation among the features (300k random test rows): highly correlated pairs and clusters.
3. Permutation importance on all positives + 300k random negatives (negatives re-weighted to the full month):
   single features (1 repeat) and feature families permuted jointly (3 repeats), as drop in AUPRC.
Writes <tables>/supplementary/importance_*.
usage: PYTHONHASHSEED=0 python importance.py      (~80 GB)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdtable import mdtable  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import BENCH, SUPP_DIR  # noqa: E402
import stage2 as f2  # noqa: E402
import stage2_views as fx  # noqa: E402

OUT = SUPP_DIR
R = BENCH; YM, ARM = 202506, "gnn_gru_t18"
FAMILIES = [  # (family, regex on the feature name); first match wins
    ("forecast: speed instability (dispersion, deceleration, shocks, spatial drop)", r"^hat_(speed_std4|p_decel|shock_|spatial_drop|std4_corridor|speed_drop_dn|curv_x_shock|exposure_x_turb|decel_x)"),
    ("forecast: congestion and queue probability", r"^hat_(p_cong|p_qtail|wet_x_cong|exposure_x_cong|exposure_x_qtail|cong_x_junc|exposure_x_dn_cong)"),
    ("forecast: speed level", r"^hat_(speed|speed_q10|v_over|speed_deficit|speed_tail|speed_dn1)"),
    ("forecast: flow, occupancy, heavy vehicles", r"^(hat_|log_hat_)"),
    ("traffic observed >= 72 h before", r"^hist_"),
    ("crash history (EB crash rates)", r"(crash|prior|_eb|eb_|hotspot)"),
    ("calendar and mobility", r"(doy|hor_|dow|weekend|friday|sunday|peak|holiday|bridge|summer|truck_ban|mob_|^hour|^month|^dia|^tip)"),
    ("weather and light", r"(fcst|rain|wind|visib|wet|precip|sun|glare|temp|cloud)"),
    ("road geometry and location", r"(geo_|^car|ang_|dcar|dcurv|junc|lane|slope|curv|elev|weave|maxspeed|radius|v_ff|cap_static|^pk|^sen|static)"),
]


def family(f):
    return next((n for n, rx in FAMILIES if re.search(rx, f)), "other")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def build_matrix():
    d = R / "stage2_data" / ARM / f"fold_{YM}"
    if not (d / "X_test.npy").exists():
        log("stage2_data missing; prep"); f2.prep(YM, ARM, R)
    return d


def fast_spearman(X):
    """Spearman correlation over pairwise-complete rows (Pearson on per-column ranks): matches scipy's nan_policy="omit" to 1e-3
    and takes seconds instead of hours on 300k x 150."""
    R = pd.DataFrame(np.asarray(X, dtype=np.float64)).rank().to_numpy(); M = ~np.isnan(R); R0 = np.where(M, R, 0.0); Mf = M.astype(float)
    n = Mf.T @ Mf; sx = R0.T @ Mf; sxx = (R0 ** 2).T @ Mf; sxy = R0.T @ R0
    with np.errstate(invalid="ignore", divide="ignore"):
        return (n * sxy - sx * sx.T) / np.sqrt((n * sxx - sx ** 2) * (n * sxx.T - sx.T ** 2))


def main():
    assert os.environ.get("PYTHONHASHSEED") == "0"
    OUT.mkdir(parents=True, exist_ok=True)
    data = build_matrix(); meta = json.load(open(data / "meta.json")); feats = meta["features"]
    Xt = np.load(data / "X_test.npy"); kt = pd.read_parquet(data / "test_keys.parquet")
    sv = pd.read_parquet(R / "stage2" / ARM / "mlp_focal" / f"fold_{YM}" / "test.parquet"); y = kt["ACCIDENT"].to_numpy()
    assert all(np.array_equal(kt[c].to_numpy(), sv[c].to_numpy()) for c in ("day_int", "sen", "pk", "ACCIDENT"))
    k = pd.read_parquet(data / "train_keys.parquet"); n = len(k)                      # the same class patches as stage2_views.run
    Xtr = np.load(data / "X_train.npy", mmap_mode="r"); sen = np.r_[np.asarray(Xtr[:, feats.index("sen")]), Xt[:, feats.index("sen")]].astype(int); del Xtr
    fx.patch(pd.concat([k, kt], ignore_index=True)[["dat", "day_int", "pk", "ACCIDENT"]], sen, ARM, YM, feats, "mlp_focal", n)
    models = [joblib.load(R / "stage2" / ARM / "mlp_focal" / f"fold_{YM}" / f"model_block{b}.joblib") for b in range(5)]
    assert all(m["features"] == feats for m in models)
    idx = n + np.arange(len(Xt))                                                        # test rows' index, as in stage2_views.run

    def score(A, rows=None):
        p = 0.0
        for m in models:
            F = np.where(np.isfinite(A), A, m["fill"]).astype(np.float32)
            p = p + np.asarray(m["model"].predict_proba(pd.DataFrame(F, columns=feats, index=idx if rows is None else idx[rows])), float) / 5
        return p
    p = score(Xt); s = sv["p"].to_numpy(float)
    chk = dict(corr_with_saved=float(np.corrcoef(p, s)[0, 1]), max_abs_diff=float(np.abs(p - s).max()), auprc_rebuilt=AP(y, p), auprc_saved=AP(y, s), auroc_rebuilt=AUC(y, p))
    log("reproduction", chk); json.dump(chk, open(OUT / "importance_reproduction_check.json", "w"), indent=1)
    # sample: all positives + 300k negatives, negatives weighted back to the full month
    rng = np.random.default_rng(0); neg = np.flatnonzero(y == 0); pos = np.flatnonzero(y == 1); nn = 300_000
    S = np.r_[pos, rng.choice(neg, nn, replace=False)]; w = np.r_[np.ones(len(pos)), np.full(nn, len(neg) / nn)]; XS, yS = Xt[S].copy(), y[S]
    base = AP(yS, score(XS, S), sample_weight=w); log(f"sample base AUPRC {base:.5f} (full month {chk['auprc_rebuilt']:.5f})")
    fam = {f: family(f) for f in feats}
    rows = []
    for j, f in enumerate(feats):
        A = XS.copy(); A[:, j] = A[rng.permutation(len(A)), j]; rows.append(dict(feature=f, family=fam[f], drop_auprc=base - AP(yS, score(A, S), sample_weight=w)))
    single = pd.DataFrame(rows).sort_values("drop_auprc", ascending=False); single["drop_share_of_base"] = single["drop_auprc"] / base
    log("single features done")
    grp = []
    for g in dict.fromkeys(fam.values()):
        cols = [j for j, f in enumerate(feats) if fam[f] == g]; d = []
        for r in range(3):
            A = XS.copy(); perm = rng.permutation(len(A)); A[:, cols] = A[perm][:, cols]; d.append(base - AP(yS, score(A, S), sample_weight=w))
        grp.append(dict(family=g, n_features=len(cols), drop_auprc=np.mean(d), drop_sd=np.std(d), drop_share_of_base=np.mean(d) / base,
                        sum_of_single_drops=single.loc[single["family"] == g, "drop_auprc"].sum()))
    grp = pd.DataFrame(grp).sort_values("drop_auprc", ascending=False)
    # correlation among features
    C = np.nan_to_num(fast_spearman(Xt[rng.choice(len(Xt), 300_000, replace=False)]))
    log("correlations done")
    top = single["feature"].head(25).tolist(); ti = [feats.index(f) for f in top]
    pairs = [dict(feature_a=feats[a], feature_b=feats[b], spearman=C[a, b]) for i, a in enumerate(ti) for b in ti[i + 1:] if abs(C[a, b]) >= .8]
    pairs = pd.DataFrame(pairs).sort_values("spearman", key=abs, ascending=False) if pairs else pd.DataFrame(columns=["feature_a", "feature_b", "spearman"])
    D = 1 - np.abs(C); np.fill_diagonal(D, 0); cl = fcluster(linkage(squareform(np.clip(D, 0, None), checks=False), "average"), t=0.2, criterion="distance")
    clusters = pd.DataFrame(dict(feature=feats, cluster=cl, family=[fam[f] for f in feats])).merge(single[["feature", "drop_auprc"]], on="feature")
    big = clusters.groupby("cluster").filter(lambda g: len(g) > 1).sort_values(["cluster", "drop_auprc"], ascending=[True, False])
    pd.DataFrame(C, index=feats, columns=feats).loc[top, top].to_csv(OUT / "importance_spearman_top25.csv")
    single.to_csv(OUT / "importance_permutation_single.csv", index=False); grp.to_csv(OUT / "importance_permutation_families.csv", index=False)
    pairs.to_csv(OUT / "importance_correlated_pairs_top25.csv", index=False); big.to_csv(OUT / "importance_correlation_clusters.csv", index=False)
    s = "# Redundant and correlated inputs; importance by feature family (proposed system, June 2025)\n\n"
    s += f"Rebuilt test matrix reproduces the saved scores: {json.dumps(chk)}.\n\nSample: {len(pos)} positives + {nn:,} negatives (weighted), base AUPRC {base:.5f}.\n"
    for cap, f in (("Feature families permuted jointly (3 repeats)", grp), ("25 most important single features", single.head(25)),
                   ("Pairs among those 25 with |Spearman| >= 0.8", pairs), ("Clusters of features with |Spearman| >= 0.8 (average linkage)", big)):
        s += f"\n## {cap}\n\n" + mdtable(f) + "\n"
    (OUT / "importance.md").write_text(s); log("DONE")


if __name__ == "__main__":
    main()
