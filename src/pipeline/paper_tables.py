#!/usr/bin/env python3
"""The benchmark tables of the paper: Tables 1, 2, 3, B.1, B.2 and B.4, and the June max-F1 operating point.

Five rolling-origin test months (May-September 2025), each scored on its own and averaged; June 2025 is also shown alone as
the reference month. Intervals and paired tests: 1,000 replicates that resample days within each month; one-sided paired
test against the proposed system (GNN-GRU gnn_gru_t18 -> MLP + focal loss). An arm is listed as missing until all its
months are finished; nothing is filled in by hand. Output: <AP7_TABLES_DIR> (default reports/tables).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

HERE = Path(__file__).resolve().parent
from bootstrap import Score  # noqa: E402
from settings import BASE, BENCH, TABLES_DIR  # noqa: E402

ROOT = BENCH
OUT = TABLES_DIR; OUT.mkdir(parents=True, exist_ok=True)
YMS = [202505, 202506, 202507, 202508, 202509]
PROP = "gnn_gru_t18"   # proposed Stage 1: GNN-GRU refitted with the best of the 30-trial search (stage1_search.py)
KEYS = ["day_int", "sen", "pk", "ACCIDENT"]; NB = 1000; NCPU = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
S1 = [(PROP, "GNN-GRU (proposed)"), ("geolstm", "BL-F1 GeoLSTM"), ("geolstm_nolag", "BL-F8 GeoLSTM, no past traffic"), ("gnn_lstm", "BL-F7 GNN-LSTM"),
      ("dcrnn", "BL-F2 DCRNN"), ("stgcn", "BL-F3 STGCN"), ("graphwavenet", "BL-F4 Graph WaveNet"), ("astgcn", "BL-F5 ASTGCN"), ("historical_average", "BL-F0 Historical Average"),
      (f"{PROP}_lstm", "GNN-GRU with an LSTM cell"), (f"{PROP}_nolag", "GNN-GRU, no past traffic"), ("gnn_gru_saved", "GNN-GRU, setting before the search")]
S2 = [("logreg", "BL-C0 Logistic Regression"), ("random_forest", "BL-C1 Random Forest"), ("xgb_smote", "BL-C2 XGBoost + SMOTE"), ("balanced_bagging_xgb", "BL-C3 Balanced Bagging XGB"),
      ("two_stage_mlp", "BL-C4 Two-stage MLP"), ("mlp_focal", "BL-C5 MLP + Focal"), ("gbdt_one_stage", "BL-C6 One-stage GBDT"), ("gbdt_two_stage", "BL-C7 Two-stage GBDT"),
      ("mlp_focal_two_stage", "BL-C8 Two-stage MLP + Focal"), ("gbdt_mlp_supervisor", "BL-C9 GBDT + MLP-Focal supervisor"), ("logreg_pk_effects", "BL-C11 LogReg + PK effects"),
      ("mlp_gated", "BL-C12 MLP Gated Blocks"), ("mlp_ctx", "BL-C13 MLP Neighbour Context"), ("mlp_prox", "BL-C14 MLP Proximity"), ("mlp_devres", "BL-C15 MLP Deviation Residual"),
      ("gbdt_cascade", "BL-C16 GBDT Screener + GBDT Supervisor"), ("gbdt_prox", "BL-T1 GBDT Proximity"), ("gbdt_resid", "BL-T2 GBDT Local Residual"), ("gbdt_mono", "BL-T3 GBDT Monotone"),
      ("gbdt_block", "BL-T4 GBDT Day-Block"), ("gbdt_focal", "BL-T5 GBDT + focal objective")]


def arms():
    a = {"stage1>mlp:" + k: ROOT / "stage2" / k / "mlp_focal" for k, _ in S1}
    a |= {f"stage1>mlp:{PROP}_2m": ROOT / "stage2" / f"{PROP}_2m" / "mlp_focal", "stage1>mlp:gnn_gru": ROOT / "stage2" / "gnn_gru" / "mlp_focal"}
    a |= {"clf:" + k: ROOT / "stage2" / PROP / k for k, _ in S2}
    a |= {"C10": BASE / "hotspot"}
    d = lambda v, c: ROOT / f"stage2_{v}" / PROP / c                   # these views do not read the forecast (except union)
    a |= {"E7": d("direct_hist", "mlp_focal"), "E8": d("direct_hist", "gbdt_one_stage"), "E9": d("direct_nohist", "gbdt_one_stage"), "E10": d("direct_nohist", "mlp_focal"),
          "E11": d("observed", "mlp_focal"), "union": d("union", "mlp_focal")}
    a |= {k: ROOT / "e2e" / v for k, v in dict(E0="e0_transformer_obs", E1="e1_msgnn_obs", E3="e3_lstm_obs", E4="e4_lstm_cov", E5="e5_transformer_cov", E6="e6_lstm_lag",
                                              E12="e12_transformer_lag", E13="e13_transformer_fcst").items()}
    return a


class Book:
    """Scores of every finished arm-month on one common row order."""

    def __init__(self):
        self.base = {m: pd.read_parquet(ROOT / "stage2" / PROP / "mlp_focal" / f"fold_{m}" / "test.parquet", columns=[*KEYS, "dat", "ym", "incident_id"]) for m in YMS}
        self.p, self.missing = {}, []
        for k, folder in arms().items():
            for m in YMS:
                q = folder / f"fold_{m}"
                if not (q / "done.json").exists():
                    self.missing.append((k, m)); continue
                t = pd.read_parquet(q / "test.parquet", columns=[*KEYS, "p"])
                assert len(t) == len(self.base[m]) and all(np.array_equal(t[c].to_numpy(), self.base[m][c].to_numpy()) for c in KEYS), (k, m)
                self.p[k, m] = t["p"].to_numpy(float)

    def have(self, k, ms):
        return all((k, m) in self.p for m in ms)

    def get(self, k, ms):
        return np.concatenate([self.p[k, m] for m in ms])


def compare(B, keys, ref, ms):
    keys = [k for k in dict.fromkeys([ref, *keys]) if B.have(k, ms)]
    b = pd.concat([B.base[m] for m in ms], ignore_index=True); y, day, ym = b["ACCIDENT"].to_numpy(np.int8), b["day_int"].to_numpy(), b["ym"].to_numpy()
    # Scores of different months come from different models and are not on one scale, so each month is scored on its own
    # and the months are averaged; days are resampled inside their month.
    rng, month = np.random.default_rng(42), []
    for m in np.unique(ym):
        i = np.flatnonzero(ym == m); D = len(np.unique(day[i]))
        month.append((i, np.stack([np.bincount(rng.integers(0, D, D), minlength=D) for _ in range(NB)]).astype(float)))
    unit = b["ym"].astype(str).to_numpy() + "_" + b["incident_id"].astype(str).to_numpy()

    def one(k):
        p, full, bs = B.get(k, ms), [], 0.0
        for i, W in month:
            s = Score(y[i], p[i], day[i]); full.append(s(np.ones(W.shape[1]))); bs = bs + np.array([s(w) for w in W]) / len(month)
            assert abs(full[-1][0] - average_precision_score(y[i], p[i])) < 1e-9
        ap, auc = np.mean(full, axis=0)
        f = np.zeros(len(y), bool)
        for m in np.unique(ym):
            i = np.flatnonzero(ym == m); f[i[np.argsort(-p[i], kind="stable")[: int(round(0.10 * len(i)))]]] = True
        return ap, auc, bs, set(unit[f & (y == 1)]), float((f & (y == 1)).sum() / f.sum())
    r = dict(zip(keys, Parallel(NCPU, backend="threading")(delayed(one)(k) for k in keys))); P = np.mean([y[i].mean() for i, _ in month]); n_inc = len(set(unit[y == 1])); out = {}
    for k, (ap, auc, bs, hit, pr) in r.items():
        o = dict(auprc=ap, lo=np.quantile(bs[:, 0], .025), hi=np.quantile(bs[:, 0], .975), auroc=auc, lift=ap / P, incidents=len(hit), n_incidents=n_inc, precision10=pr)
        if k != ref and not np.array_equal(bs, r[ref][2]):   # an arm that is the reference itself is not compared with it
            d, e = r[ref][2][:, 0] - bs[:, 0], r[ref][2][:, 1] - bs[:, 1]
            g, l = len(r[ref][3] - hit), len(hit - r[ref][3])
            o.update(diff=r[ref][0] - ap, diff_lo=np.quantile(d, .025), diff_hi=np.quantile(d, .975), p_worse=(1 + (d <= 0).sum()) / (NB + 1), p_better=(1 + (d >= 0).sum()) / (NB + 1),
                     diff_auroc=r[ref][1] - auc, auroc_lo=np.quantile(e, .025), auroc_hi=np.quantile(e, .975), p_auroc_worse=(1 + (e <= 0).sum()) / (NB + 1),
                     p_auroc_better=(1 + (e >= 0).sum()) / (NB + 1), p_incidents=binomtest(g, g + l).pvalue if g + l else 1.0)
        out[k] = o
    return out


def star(o):
    if "p_worse" not in o:
        return ""
    return "$^{**}$" if o["p_worse"] < .01 else "$^{*}$" if o["p_worse"] < .05 else "$^{\\dagger\\dagger}$" if o["p_better"] < .01 else "$^{\\dagger}$" if o["p_better"] < .05 else ""


def write(name, head, body, caption, label, cols):
    (OUT / name).write_text("% Generated by paper_tables.py. Requires: booktabs.\n\\begin{table*}[t]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\resizebox{\\textwidth}{!}{%\n"
                            "\\begin{tabular}{" + cols + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")


REF = f"stage1>mlp:{PROP}"


def table2(B):
    ref = REF; pre = "stage1>mlp:"
    a = [(pre + k, n) for k, n in S1]
    b = [("clf:" + k, n + (" (proposed)" if k == "mlp_focal" else "")) for k, n in S2] + [("C10", "BL-C10 Historical risk (EB hotspot)")]
    c = [("E7", "BL-E7 MLP-Focal on past traffic ($\\geq$72 h)"), ("E8", "BL-E8 GBDT on past traffic ($\\geq$72 h)"), ("E9", "BL-E9 Direct GBDT, covariates only"), ("E10", "BL-E10 Direct MLP-Focal, covariates only"),
         ("E4", "BL-E4 LSTM e2e, covariates only"), ("E5", "BL-E5 Transformer e2e, covariates only"), ("E6", "BL-E6 LSTM e2e, past traffic ($\\geq$72 h)"),
         ("E12", "BL-E12 Transformer e2e, past traffic ($\\geq$72 h)")]
    d = [(ref, "GNN-GRU + MLP + Focal (proposed)"), ("E13", "BL-E13 GNN-GRU forecast + Transformer (second fit of the forecaster)"),
         ("E11", "BL-E11 MLP-Focal on measured traffic (real-time ref.)"), ("E0", "BL-E0 Transformer e2e (measured traffic, real-time ref.)"),
         ("E1", "BL-E1 MSGNN e2e (measured traffic, real-time ref.)"), ("E3", "BL-E3 LSTM e2e (measured traffic, real-time ref.)")]
    keys = [k for p in (a, b, c, d) for k, _ in p]
    j, f = compare(B, keys, ref, [202506]), compare(B, keys, ref, YMS); rows, body = [], []
    for t, p in (("(a) Stage-1 forecaster swap (Stage-2 fixed)", a), ("(b) Stage-2 classifier swap (Stage-1 fixed)", b), ("(c) No decomposition (72-hour-admissible inputs only)", c),
                 ("(d) Complete systems; measured-traffic rows are real-time references", d)):
        body += ([] if not body else ["\\midrule"]) + [f"\\multicolumn{{7}}{{l}}{{\\itshape {t}}} \\\\", "\\midrule"]
        for k, n in sorted(p, key=lambda q: -(f.get(q[0]) or j.get(q[0]) or {"auprc": -1})["auprc"]):
            x, z = j.get(k), f.get(k); rows.append(dict(panel=t[:3], arm=k, label=n, **{f"june_{q}": v for q, v in (x or {}).items()}, **{f"five_{q}": v for q, v in (z or {}).items()}))
            if not (x or z):
                continue
            g = lambda o: f"{o['auprc']:.4f} [{o['lo']:.4f}, {o['hi']:.4f}]{star(o)} & {o['auroc']:.3f}" if o else "-- & --"
            n = f"\\textbf{{{n}}}" if "(proposed)" in n else n
            body.append(f"{n} & {g(x)} & {g(z)} & " + (f"{z['lift']:.1f}$\\times$ & {z['incidents']}" if z else "-- & --") + " \\\\")
    pd.DataFrame(rows).to_csv(OUT / "table2_benchmark.csv", index=False); n = next(iter(f.values()))["n_incidents"] if f else 0
    write("table2_benchmark.tex", "Model & AUPRC, June [95\\% CI] & AUROC, June & AUPRC, mean of May--Sep [95\\% CI] & AUROC & Lift & Incidents", body,
          "Crash-prediction benchmark. June 2025 is the reference month (1{,}728{,}000 segment-intervals, base rate 0.19\\%); May--September is the mean of the five rolling-origin months (8{,}812{,}800 "
          f"segment-intervals, base rate 0.20\\%). Intervals are 1000-replicate day-block 95\\% confidence intervals. $^{{*}}$, $^{{**}}$: worse than the proposed system at $p<0.05$, $p<0.01$; $^{{\\dagger}}$, $^{{\\dagger\\dagger}}$: better "
          f"(paired day-block bootstrap, one-sided, not corrected for the number of rows). Incidents: how many of the {n} incidents are reached when each month flags its top 10\\% of segment-intervals.",
          "tab:benchmark", "l cc cccc")
    return pd.DataFrame(rows)


def table1(B):
    rows = []
    for m in YMS:
        z = ROOT / "cache" / str(m); k = pd.read_parquet(z / "keys.parquet"); k = k[k["block_id"] == -1]; Y = np.load(z / "Y.npy", mmap_mode="r")
        o = np.asarray(Y[k["t_ix"].min():])[k["t_ix"].to_numpy() - k["t_ix"].min(), k["s_ix"].to_numpy(), k["p_ix"].to_numpy()]; obs = {"mean_speed": o[:, 0], "intTot": o[:, 1], "intP": o[:, 1] * o[:, 3]}
        for a, n in S1 + [("gnn_gru", "GNN-GRU, setting before the search, rerun"), (f"{PROP}_2m", "GNN-GRU, two training months")]:
            d = ROOT / "stage1" / a / f"fold_{m}"; c = ["dat", "sen", "pk", "hat_speed", "hat_vol", "hat_hv_frac"]
            if a == "gnn_gru_saved":
                t = pd.read_parquet(BASE / "gnn_gru" / f"fold_{m}" / "s1_all.parquet", columns=c, filters=[("block_id", "==", -1)])
            elif (d / "s1_test.parquet").exists():
                t = pd.read_parquet(d / "s1_test.parquet", columns=c)
            elif (d / "s1_all.parquet").exists():
                t = pd.read_parquet(d / "s1_all.parquet", columns=c, filters=[("block_id", "==", -1)])
            else:
                continue
            assert np.array_equal(t["dat"].to_numpy(), k["dat"].to_numpy()) and np.array_equal(t["pk"].to_numpy(), k["pk"].to_numpy()) and np.array_equal(t["sen"].to_numpy(), k["sen"].to_numpy())
            hat = {"mean_speed": t["hat_speed"], "intTot": t["hat_vol"], "intP": np.maximum(t["hat_vol"], 0) * t["hat_hv_frac"].clip(0, 1)}
            for ch in obs:
                r, e = obs[ch].astype(float), hat[ch].to_numpy(float) - obs[ch].astype(float); nz = np.abs(r) > 1e-6
                rows.append(dict(arm=a, label=n, ym=m, channel=ch, rmse=np.sqrt((e ** 2).mean()), mae=np.abs(e).mean(), r2=1 - (e ** 2).sum() / ((r - r.mean()) ** 2).sum(), mape=100 * np.mean(np.abs(e[nz]) / np.abs(r[nz]))))
    t = pd.DataFrame(rows); t.to_csv(OUT / "table1_forecasting_by_month.csv", index=False)
    for tag, sel in (("june", t[t["ym"] == 202506]), ("five_months", t)):
        q = sel[sel["arm"].isin([a for a, _ in S1])].groupby(["label", "channel"])[["rmse", "mae", "r2", "mape"]].mean().unstack("channel"); q = q.sort_values(("rmse", "mean_speed"))
        fm = dict(rmse="{:.2f}", mae="{:.2f}", r2="{:.3f}", mape="{:.1f}")
        body = [(f"\\textbf{{{n}}}" if "(proposed)" in n else n) + " & " + " & ".join(fm[s].format(w[s, c]) for c in ("mean_speed", "intTot", "intP") for s in fm) + " \\\\" for n, w in q.iterrows()]
        write(f"table1_forecasting_{tag}.tex", " & \\multicolumn{4}{c}{mean\\_speed} & \\multicolumn{4}{c}{intTot} & \\multicolumn{4}{c}{intP} \\\\\n\\cmidrule(lr){2-5} \\cmidrule(lr){6-9} \\cmidrule(lr){10-13}\n"
              "Model" + " & RMSE & MAE & $R^2$ & MAPE\\%" * 3, body, "Stage-1 traffic-forecasting error " + ("on the held-out month (June 2025)" if tag == "june" else "averaged over the five test months (May--September 2025)") +
              ". Every model is trained on all data before the test month and reads the same 72-hour-admissible inputs: calendar, weather forecast, road geometry and traffic observed at least 72\\,h earlier, except the rows marked ``no past traffic''.",
              "tab:forecasting", "l cccc cccc cccc")
    return t


def max_f1_point(B, ms=(202506,)):
    """June operating point of the proposed system at the F1-optimal threshold, chosen on June itself, with incident timing
    (an incident's onset = its first positive interval + 15 min, i.e. its first SCT stamp)."""
    b = pd.concat([B.base[m] for m in ms], ignore_index=True); p, y = B.get(REF, ms), b["ACCIDENT"].to_numpy()
    pr, rc, th = precision_recall_curve(y, p); f1 = np.where(pr[:-1] + rc[:-1] > 0, 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12), 0.0); thr = float(th[int(np.argmax(f1))])
    inc = b["ym"].astype(str) + "_" + b["incident_id"].astype(str); on = b[y == 1].assign(inc=inc[y == 1]).groupby("inc")["dat"].min() + pd.Timedelta(minutes=15)
    o = np.lexsort((b["dat"].to_numpy(), b["pk"].to_numpy(), b["sen"].to_numpy())); s = b.iloc[o]; ps, ys = p[o], y[o]
    f = ps >= thr; g = s[f]; hit = ys[f] == 1
    new = (g["sen"].diff() != 0) | (g["pk"].diff() != 0) | (g["dat"].diff() > pd.Timedelta(minutes=10)); ep = new.cumsum().to_numpy()   # alarm episodes
    c = g[hit].assign(inc=(g["ym"].astype(str) + "_" + g["incident_id"].astype(str))[hit]); first = c.groupby("inc")["dat"].min()
    r = dict(point="max-F1", threshold=thr, precision=hit.mean(), recall=hit.sum() / y.sum(), positives=int(hit.sum()), n_positive=int(y.sum()), flagged_km_h=f.sum() / 12,
             flagged_share=f.mean(), incidents=len(first), n_incidents=len(on), flagged_before_onset=int((first < on.reindex(first.index)).sum()),
             episodes=int(ep.max()) if len(ep) else 0, episode_precision=float(pd.Series(hit).groupby(ep).any().mean()) if len(ep) else np.nan)
    pd.DataFrame([r]).to_csv(OUT / "max_f1_june.csv", index=False); return pd.DataFrame([r])


def small_tables(B):
    rows = []                                                      # Table 3: monthly retraining and training-data quantity
    for a, n in ((REF, "proposed run"), (f"stage1>mlp:{PROP}_2m", "two training months"),
                 ("stage1>mlp:gnn_gru_saved", "setting before the search")):
        for m in [*YMS, "all"]:
            ms = YMS if m == "all" else [m]
            if B.have(a, ms):
                v = [(average_precision_score(y, B.p[a, q]), roc_auc_score(y, B.p[a, q]), y.mean()) for q in ms for y in [B.base[q]["ACCIDENT"].to_numpy()]]
                ap, auc, P = np.mean(v, axis=0); rows.append(dict(run=n, month=m, auprc=ap, auroc=auc, base_rate=P, lift=ap / P))
    pd.DataFrame(rows).to_csv(OUT / "table3_retraining_and_data_quantity.csv", index=False)
    rows = []                                                      # Table B.4: lead time of measured traffic
    for lab, v in (("same interval, full feature set (BL-E11)", "observed"), ("same interval, forecast and measured values together", "union"),
                   ("same interval, lag features", "lag0"), *((f"{h} h earlier", f"lag{h}") for h in (1, 3, 8, 24, 48, 72))):
        for m in YMS:
            d = ROOT / f"stage2_{v}" / PROP / "mlp_focal" / f"fold_{m}" / "done.json"
            if d.exists():
                j = json.load(open(d)); rows.append(dict(measured=lab, month=m, auprc=j["auprc"], auroc=j["auroc"], lift=j["auprc"] / B.base[m]["ACCIDENT"].mean()))
    pd.DataFrame(rows).to_csv(OUT / "tableB4_lead_time.csv", index=False)
    rows = []                                                      # Table B.2: frozen model, trained before 1 May, never updated
    q = ROOT / "stage2" / PROP / "mlp_focal" / "fold_20250509"
    if (q / "done.json").exists():
        t = pd.read_parquet(q / "test.parquet", columns=["ym", "ACCIDENT", "p"]); u = t[t["ym"] == 202506]; pr, rc, th = precision_recall_curve(u["ACCIDENT"], u["p"]); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12); thr = th[np.argmax(f1[:-1])]
        for m, g in t.groupby("ym"):
            fl = g["p"] >= thr; tp = int((fl & (g["ACCIDENT"] == 1)).sum()); P = g["ACCIDENT"].mean(); ap = average_precision_score(g["ACCIDENT"], g["p"])
            re = average_precision_score(g["ACCIDENT"], B.p[REF, m]) if (REF, m) in B.p else np.nan
            rows.append(dict(month=m, base_rate=P, auprc=ap, lift=ap / P, precision=tp / max(int(fl.sum()), 1), recall=tp / g["ACCIDENT"].sum(), auprc_retrained_monthly=re, threshold=thr))
    pd.DataFrame(rows).to_csv(OUT / "tableB2_frozen_model.csv", index=False)
    rows = []                                                      # Table B.1: every arm, every month
    for k in dict.fromkeys(k for k, _ in B.p):
        r = dict(arm=k)
        for m in YMS:
            if (k, m) in B.p:
                y = B.base[m]["ACCIDENT"].to_numpy(); ap = average_precision_score(y, B.p[k, m]); r |= {f"auprc_{m}": ap, f"lift_{m}": ap / y.mean(), f"auroc_{m}": roc_auc_score(y, B.p[k, m])}
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "tableB1_all_arms_by_month.csv", index=False)


def main():
    B = Book(); n = len(arms()); done = sum(B.have(k, YMS) for k in arms())
    print(f"{done} of {n} arms complete; {len(B.missing)} arm-months missing"); pd.DataFrame(B.missing, columns=["arm", "ym"]).to_csv(OUT / "missing.csv", index=False)
    if B.have(REF, YMS):
        t = table2(B); c = [q for q in ("panel", "label", "june_auprc", "june_auroc", "five_auprc", "five_auroc", "five_diff", "five_p_worse", "five_p_better", "five_incidents", "five_p_incidents") if q in t]
        print("\nTable 2"); print(t.loc[t["june_auprc"].notna(), c].round(4).to_string(index=False))
        print(max_f1_point(B).round(4).to_string(index=False))
    else:
        print(f"\nproposed arm {REF} not complete yet")
    small_tables(B)
    t = table1(B); print("\nTable 1, five-month mean"); print(t.groupby(["label", "channel"])[["r2", "rmse"]].mean().unstack().round(3).to_string())
    for q in ("table3_retraining_and_data_quantity", "tableB4_lead_time", "tableB2_frozen_model"):
        try: print(f"\n{q}"); print(pd.read_csv(OUT / f"{q}.csv").round(4).to_string(index=False))
        except pd.errors.EmptyDataError: print("  nothing finished yet")
    print("\nTABLES DONE")


if __name__ == "__main__":
    main()
