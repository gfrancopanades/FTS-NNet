#!/usr/bin/env python3
"""Table S5b: does training on the +-15-min label instead of the raw stamps change the lift?

One GNN-GRU forecast (the second fit of the proposed forecaster, settings.REFIT: the classifier is refitted, so it needs
the forecast of the training rows) feeds MLP + focal trained twice: on the +-15-min label (stage2.py / stage2_views.py,
stage2/REFIT/mlp_focal) and on the raw stamps only (stage2_views.py --view rawlabel, stage2_rawlabel/REFIT/mlp_focal).
Both models are scored against both labels, in each of the five test months.
Paired day-block bootstrap (days resampled within each month, the same days for both models) for the difference in lift.
Writes <tables>/supplementary/tableS5b_raw_label_training.{md,csv}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdtable import mdtable  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import BENCH, REFIT, SUPP_DIR  # noqa: E402
from ap7_data import TRAIN_START, load_raw_stamps  # noqa: E402

OUT = SUPP_DIR
R = BENCH
MS = [202505, 202506, 202507, 202508, 202509]
PAIRS = [(REFIT, m, REFIT, REFIT) for m in MS]
B = 300


def raw_of(b, m):
    end = (pd.Timestamp(f"{m // 100}-{m % 100:02d}-01") + pd.offsets.MonthBegin(1))
    st = load_raw_stamps(TRAIN_START, str(end))
    t5 = lambda d: pd.to_datetime(d).to_numpy("datetime64[ns]").astype(np.int64) // 300_000_000_000
    key = lambda t, s, q: (t * 2 + np.asarray(s, np.int64)) * 1000 + np.asarray(q, np.int64)
    r = np.isin(key(t5(b["dat"]), b["sen"], b["pk"]), key(t5(st["dat"]), st["sen"], st["pk"]))
    assert (b["ACCIDENT"].to_numpy()[r] == 1).all()
    return r.astype(np.int8)


def scores(path, b):
    t = pd.read_parquet(path / "test.parquet", columns=["day_int", "sen", "pk", "p"])
    assert len(t) == len(b) and all(np.array_equal(t[c].to_numpy(), b[c].to_numpy()) for c in ("day_int", "sen", "pk")), path
    return t["p"].to_numpy(float)


def detected(inc, p, c):
    f = p >= np.quantile(p, 1 - c); ids = inc[inc >= 0]
    return pd.Series(f[inc >= 0]).groupby(ids).any().mean()


def main():
    rows, boot = [], []; OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for seed, m, s15, sraw in PAIRS:
        a, z = R / "stage2" / s15 / "mlp_focal" / f"fold_{m}", R / "stage2_rawlabel" / sraw / "mlp_focal" / f"fold_{m}"
        if not ((a / "test.parquet").exists() and (z / "test.parquet").exists()):
            print("missing", seed, m, a.exists(), z.exists()); continue
        b = pd.read_parquet(R / "stage2" / "gnn_gru_t18" / "mlp_focal" / f"fold_{m}" / "test.parquet", columns=["dat", "day_int", "sen", "pk", "ACCIDENT", "incident_id"])
        lab = {"+-15 min": b["ACCIDENT"].to_numpy(np.int8), "raw stamps": raw_of(b, m)}
        P = {"+-15 min": scores(a, b), "raw stamps": scores(z, b)}
        inc = b["incident_id"].to_numpy()
        for tr, p in P.items():
            for sc, y in lab.items():
                top5 = p >= np.quantile(p, .95)
                rows.append(dict(seed=seed, ym=m, trained_on=tr, scored_on=sc, positives=int(y.sum()), base_rate=y.mean(), auprc=AP(y, p),
                                 auroc=AUC(y, p), lift=AP(y, p) / y.mean(), top5_precision=y[top5].mean(), top5_lift=y[top5].mean() / y.mean(),
                                 **{f"incidents_detected{int(c * 100)}": detected(inc, p, c) for c in (0.01, 0.05, 0.10)}))
        # paired day-block bootstrap of lift(+-15-trained) - lift(raw-trained), per scoring label
        days = b["day_int"].to_numpy(); ud = np.unique(days); pos = np.searchsorted(ud, days)
        for _ in range(B):
            w = np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud))[pos].astype(float)
            r = dict(seed=seed, ym=m)
            for sc, y in lab.items():
                r[f"{sc}|d"] = AP(y, P["+-15 min"], sample_weight=w) - AP(y, P["raw stamps"], sample_weight=w)
                r[f"{sc}|b"] = np.average(y, weights=w)
            boot.append(r)
        print("done", seed, m, flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / "tableS5b_raw_label_training.csv", index=False)
    num = [c for c in d.columns if c not in ("seed", "ym", "trained_on", "scored_on")]
    mean = d.groupby(["seed", "trained_on", "scored_on"])[num].mean().reset_index()
    mean["lift"] = mean["auprc"] / mean["base_rate"]                            # five-month lift = mean AUPRC / mean base rate,
    mean["top5_lift"] = mean["top5_precision"] / mean["base_rate"]              # as in Table 2
    mean.insert(1, "months", d.groupby(["seed", "trained_on", "scored_on"])["ym"].nunique().to_numpy())
    bt = pd.DataFrame(boot); ci = []
    for seed, g in bt.groupby("seed"):
        nm = g["ym"].nunique(); k = np.arange(len(g)) % B                        # draw i of every month -> one pooled draw
        for sc in ("+-15 min", "raw stamps"):
            gk = g.assign(k=k).groupby("k"); v = (gk[f"{sc}|d"].mean() / gk[f"{sc}|b"].mean()).to_numpy()
            pt = mean[(mean.seed == seed) & (mean.scored_on == sc)].set_index("trained_on")["lift"]
            ci.append(dict(seed=seed, months=nm, scored_on=sc, lift_trained_15=pt["+-15 min"], lift_trained_raw=pt["raw stamps"],
                           difference=pt["+-15 min"] - pt["raw stamps"], ci_low=np.quantile(v, .025), ci_high=np.quantile(v, .975),
                           share_draws_15_better=float((v > 0).mean())))
    ci = pd.DataFrame(ci); ci.to_csv(OUT / "tableS5b_raw_label_training_difference.csv", index=False)
    s = ("# Table S5b. Training on the raw stamps instead of the +-15-min label (MLP + focal on the same GNN-GRU forecast)\n\n"
         f"Each pair shares one Stage-1 forecast ({REFIT}, the second fit of the proposed forecaster); only the Stage-2 training label "
         "differs. Both models are scored against both labels. lift = AUPRC / base rate (over the five months: mean AUPRC / mean base "
         "rate, as in Table 2). incidents_detectedX: share of the month's incidents "
         "with a crash-affected cell in the top X %. Difference: lift of the +-15-trained model minus lift of the raw-trained model, with a "
         f"paired day-block bootstrap ({B} draws, days resampled within each month, months pooled as above).\n\n"
         "## Mean over the five months\n\n" + mdtable(mean) + "\n\n## Difference in lift (+-15-trained minus raw-trained)\n\n" + mdtable(ci) +
         "\n\n## Per month\n\n" + mdtable(d) + "\n")
    (OUT / "tableS5b_raw_label_training.md").write_text(s)
    print(s)


if __name__ == "__main__":
    main()
