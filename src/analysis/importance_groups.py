#!/usr/bin/env python3
"""Tables S10a/S10b and the data of Fig. 7: grouped permutation importance (proposed system, June 2025, the five saved block models).

Changes from importance.py (whose single-feature results are kept):
- hat_speed_tail_gap = max(0, forecast mean speed - forecast 10th-percentile speed) measures the spread of the forecast speed
  distribution, so it is grouped with dispersion and instability, not with speed level;
- hour, minute of day, darkness, twilight, location id and segment join their families (no "other" family), and
  cold_curve_risk (near-freezing forecast x curvature) joins weather, like wet_curve_risk;
- families are permuted 5 times instead of 3;
- nested groups: every feature derived from the forecast speed (level + dispersion), every Stage-1 forecast feature, and
  every traffic feature (forecast + observed >= 72 h before);
- every cluster of features with |Spearman| >= 0.8 (average linkage, as in importance.py) is permuted jointly (3 repeats).
Same sample as importance.py (all positives + the same 300k negatives, weighted to the full month).
Writes <tables>/supplementary/tableS10_* (run importance.py first).
usage: PYTHONHASHSEED=0 python importance_groups.py      (~80 GB)
"""
from __future__ import annotations

import json
import re

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import average_precision_score as AP

import importance as ij
from mdtable import mdtable

LEVEL, DISP = "forecast: speed level", "forecast: speed dispersion and instability"
FAMILIES = [(DISP if n.startswith("forecast: speed instability") else n, rx) for n, rx in ij.FAMILIES]
FAMILIES = [(n, rx.replace("speed_tail|", "") if n == LEVEL else (rx.replace("^hat_(", "^hat_(speed_tail_gap|") if n == DISP else rx)) for n, rx in FAMILIES]
FAMILIES.sort(key=lambda t: t[0] != DISP)                                                # dispersion first: first match wins
EXTRA = {"calendar and mobility": r"|^hor$|^min_of_day$", "weather and light": r"|is_dark|is_twilight|cold_curve",  # no "other" family
         "road geometry and location": r"|^loc_id$|^segment$"}
FAMILIES = [(n, rx + EXTRA.get(n, "")) for n, rx in FAMILIES]


def family(f):
    return next((n for n, rx in FAMILIES if re.search(rx, f)), "other")


def main():
    assert ij.os.environ.get("PYTHONHASHSEED") == "0"
    R, YM, ARM, OUT = ij.R, ij.YM, ij.ARM, ij.OUT; OUT.mkdir(parents=True, exist_ok=True)
    data = ij.build_matrix(); meta = json.load(open(data / "meta.json")); feats = meta["features"]
    Xt = np.load(data / "X_test.npy"); kt = pd.read_parquet(data / "test_keys.parquet"); y = kt["ACCIDENT"].to_numpy()
    k = pd.read_parquet(data / "train_keys.parquet"); n = len(k)
    Xtr = np.load(data / "X_train.npy", mmap_mode="r"); sen = np.r_[np.asarray(Xtr[:, feats.index("sen")]), Xt[:, feats.index("sen")]].astype(int); del Xtr
    ij.fx.patch(pd.concat([k, kt], ignore_index=True)[["dat", "day_int", "pk", "ACCIDENT"]], sen, ARM, YM, feats, "mlp_focal", n)
    models = [joblib.load(R / "stage2" / ARM / "mlp_focal" / f"fold_{YM}" / f"model_block{b}.joblib") for b in range(5)]
    assert all(m["features"] == feats for m in models)
    idx = n + np.arange(len(Xt))

    def score(A, rows):
        p = 0.0
        for m in models:
            F = np.where(np.isfinite(A), A, m["fill"]).astype(np.float32)
            p = p + np.asarray(m["model"].predict_proba(pd.DataFrame(F, columns=feats, index=idx[rows])), float) / 5
        return p
    rng = np.random.default_rng(0); neg = np.flatnonzero(y == 0); pos = np.flatnonzero(y == 1); nn = 300_000
    S = np.r_[pos, rng.choice(neg, nn, replace=False)]; w = np.r_[np.ones(len(pos)), np.full(nn, len(neg) / nn)]; XS, yS = Xt[S].copy(), y[S]
    base = AP(yS, score(XS, S), sample_weight=w); ij.log(f"sample base AUPRC {base:.5f}")
    single = pd.read_csv(OUT / "importance_permutation_single.csv").set_index("feature")["drop_auprc"]
    rng = np.random.default_rng(1)

    def drop(cols, reps):
        d = []
        for _ in range(reps):
            A = XS.copy(); perm = rng.permutation(len(A)); A[:, cols] = A[perm][:, cols]; d.append(base - AP(yS, score(A, S), sample_weight=w))
        return float(np.mean(d)), float(np.std(d))

    fam = {f: family(f) for f in feats}
    groups = {g: [f for f in feats if fam[f] == g] for g in dict.fromkeys(fam.values())}
    nested = {"all features derived from the forecast speed (level + dispersion and instability)": groups[LEVEL] + groups[DISP],
              "all Stage-1 forecast features": [f for f in feats if re.match(r"^(hat_|log_hat_)", f)],
              "all traffic features (forecast + observed >= 72 h before)": [f for f in feats if re.match(r"^(hat_|log_hat_|hist_)", f)]}
    rows = []
    for kind, gs in (("family", groups), ("nested", nested)):
        for g, fs in gs.items():
            m, sd = drop([feats.index(f) for f in fs], 5)
            rows.append(dict(kind=kind, group=g, n_features=len(fs), drop_auprc=m, drop_sd=sd, drop_share_of_base=m / base,
                             sum_of_single_drops=float(single.reindex(fs).sum())))
            ij.log("group", g, f"{m:.5f}")
    grp = pd.DataFrame(rows).sort_values(["kind", "drop_auprc"], ascending=[True, False])
    # clusters of correlated features (same construction as importance.py), each permuted jointly
    C = np.nan_to_num(ij.fast_spearman(Xt[np.random.default_rng(0).choice(len(Xt), 300_000, replace=False)]))
    D = 1 - np.abs(C); np.fill_diagonal(D, 0); cl = fcluster(linkage(squareform(np.clip(D, 0, None), checks=False), "average"), t=0.2, criterion="distance")
    crow = []
    for c in np.unique(cl):
        fs = [feats[j] for j in np.flatnonzero(cl == c)]
        if len(fs) < 2:
            continue
        m, sd = drop([feats.index(f) for f in fs], 3)
        crow.append(dict(cluster=int(c), n_features=len(fs), features=" ".join(sorted(fs, key=lambda f: -single.get(f, 0))),
                         families=" | ".join(sorted({fam[f] for f in fs})), drop_auprc=m, drop_sd=sd, drop_share_of_base=m / base,
                         sum_of_single_drops=float(single.reindex(fs).sum()), max_single_drop=float(single.reindex(fs).max())))
    ij.log("clusters done")
    clus = pd.DataFrame(crow).sort_values("drop_auprc", ascending=False)
    pd.DataFrame(dict(feature=feats, family=[fam[f] for f in feats])).to_csv(OUT / "tableS10_family_map.csv", index=False)
    grp.to_csv(OUT / "tableS10a_permutation_groups.csv", index=False); clus.to_csv(OUT / "tableS10b_permutation_clusters.csv", index=False)
    s = "# Tables S10a/S10b. Grouped permutation importance (proposed system, June 2025)\n\n"
    s += (f"Same sample as importance.py ({len(pos)} positives + {nn:,} weighted negatives), base AUPRC {base:.5f}. hat_speed_tail_gap (forecast mean "
          "minus forecast 10th-percentile speed) is grouped with dispersion and instability. Families and nested groups: 5 repeats; clusters "
          "(|Spearman| >= 0.8, average linkage): 3 repeats.\n")
    for cap, f in (("Families and nested groups permuted jointly", grp), ("Clusters of correlated features permuted jointly", clus)):
        s += f"\n## {cap}\n\n" + mdtable(f) + "\n"
    (OUT / "tableS10_groups.md").write_text(s); ij.log("DONE")


if __name__ == "__main__":
    main()
