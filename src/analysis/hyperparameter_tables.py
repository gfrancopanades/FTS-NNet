#!/usr/bin/env python3
"""Appendix D: the settings every benchmark model used in each test month, read from the run outputs.

Writes  tableD_stage2_settings.csv    classifiers (forecast view) and direct / observed / union arms: tuned and default values, months using each
        tableD_forecaster_pilots.csv  Stage-1 forecasters other than the tuned GNN-GRU: pilot grid and selected setting
        tableD_e2e_lr.csv             end-to-end networks: learning rate chosen per month
(in <tables>/supplementary). Search spaces and trial counts come from the tuning table the pipeline reads
(experiments/stage2_tuned_hyperparameters.csv).
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import BENCH, STAGE2_TUNED, SUPP_DIR  # noqa: E402

R, TUNED, OUT = BENCH, STAGE2_TUNED, SUPP_DIR
MS = (202505, 202506, 202507, 202508, 202509)
VIEWS = {"stage2/gnn_gru_t18": "72-h forecast (Stage-2 swap)", "stage2_direct_hist/gnn_gru_t18": "covariates + traffic >= 72 h (no forecast)",
         "stage2_direct_nohist/gnn_gru_t18": "covariates only (no forecast)", "stage2_observed/gnn_gru_t18": "measured traffic (real-time reference)",
         "stage2_union/gnn_gru_t18": "forecast + measured traffic (real-time reference)"}


def main():
    t = pd.read_csv(TUNED); OUT.mkdir(parents=True, exist_ok=True)
    t = t[t["key"].str.startswith("C2_")].drop_duplicates("paper_id").set_index("paper_id")
    rows = []
    for view, lab in VIEWS.items():
        for tok in sorted(os.listdir(R / view)):
            ds = [json.load(open(f)) for m in MS if (f := R / view / tok / f"fold_{m}" / "done.json").exists()]
            if not ds:
                continue
            pid = ds[0].get("paper_id", "")
            tuned = next((d["params"] for d in ds if d.get("selected") == "paper_tuned"), None)
            default = next((d["params"] for d in ds if d.get("selected") == "default"), None)
            rows.append(dict(view=lab, paper_id=pid, token=tok, months=len(ds),
                             months_tuned=" ".join(str(d["test_ym"])[-2:] for d in ds if d.get("selected") == "paper_tuned"),
                             months_default=" ".join(str(d["test_ym"])[-2:] for d in ds if d.get("selected") == "default"),
                             tuned=json.dumps(tuned) if tuned else "", default=json.dumps(default) if default else "",
                             trials=int(t.loc[pid, "trials"]) if pid in t.index else None,
                             search_space=t.loc[pid, "search_space"] if pid in t.index else ""))
    pd.DataFrame(rows).to_csv(OUT / "tableD_stage2_settings.csv", index=False)
    pil = []
    for f in sorted(R.glob("pilot_*.json")):
        d = json.load(open(f))
        pil.append(dict(arch=d["arch"], data=d["data"], grid="; ".join(f"{r['window']} / {r['lr']:g}: {r['best_val']:.4f}" for r in d["results"]),
                        selected_window=d["selected"]["window"], selected_lr=d["selected"]["lr"]))
    pd.DataFrame(pil).to_csv(OUT / "tableD_forecaster_pilots.csv", index=False)
    e2e = []
    for tok in sorted(os.listdir(R / "e2e")):
        ds = [json.load(open(f)) for m in MS if (f := R / "e2e" / tok / f"fold_{m}" / "done.json").exists()]
        if ds:
            e2e.append(dict(paper_id=ds[0].get("paper_id"), token=tok, architecture=ds[0].get("architecture"), inputs=ds[0].get("inputs"),
                            grid=" ".join(ds[0].get("validation", {})), lr_by_month=" ".join(f"{str(d['test_ym'])[-2:]}:{d['lr']:g}" for d in ds)))
    pd.DataFrame(e2e).to_csv(OUT / "tableD_e2e_lr.csv", index=False)
    print(len(rows), "classifier rows;", len(pil), "forecasters;", len(e2e), "end-to-end")


if __name__ == "__main__":
    main()
