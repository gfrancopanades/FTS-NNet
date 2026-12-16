#!/usr/bin/env python3
"""Tables S11 and S12: checks that refit the proposed classifier on a second fit of the proposed forecaster (settings.REFIT).

Refitting the classifier needs the Stage-1 forecast of the training rows, so both checks read the second fit of the proposed
GNN-GRU (stage1_search.py --fit <REFIT>) and are compared with that fit's own MLP + focal run (stage2/<REFIT>/mlp_focal),
with the day-resampling comparison of Table 2 (paper_tables.compare: days resampled within each month, 1,000 replicates).
  Table S11  loss ablation (loss_ablation.py): the MLP retrained with only the loss changed, plus the existing focal /
             non-focal pairs of Table 2 (BL-C4 vs BL-C8, BL-C6 vs BL-T5) for reference
  Table S12  crash-rate features of the training rows estimated strictly from earlier calendar months (pastonly_crash_rates.py)
             instead of out-of-fold across the training blocks
Writes <tables>/supplementary/tableS11_loss_ablation.{csv,md} and tableS12_past_only_crash_rates.{csv,md}.
usage: python refit_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mdtable import mdtable  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from settings import BENCH, REFIT, SUPP_DIR  # noqa: E402
import paper_tables as T  # noqa: E402

MON = {202505: "May", 202506: "Jun", 202507: "Jul", 202508: "Aug", 202509: "Sep"}
REF = f"refit:{REFIT}"
ABL = {"focal": "focal loss, alpha and gamma as selected (rerun)", "gamma_only": "focal gamma only (alpha = 0.5)",
       "alpha_only": "focal alpha only (gamma = 0)", "weighted_bce": "class-weighted cross-entropy (alpha = 1 - positive share)",
       "bce": "plain cross-entropy"}
PAIRS = {"clf:two_stage_mlp": "two-stage MLP, class-weighted cross-entropy (BL-C4)", "clf:mlp_focal_two_stage": "two-stage MLP, focal loss (BL-C8)",
         "clf:gbdt_one_stage": "GBDT, class-weighted log-loss (BL-C6)", "clf:gbdt_focal": "GBDT, focal objective (BL-T5)"}


def arms():
    a = {REF: BENCH / "stage2" / REFIT / "mlp_focal", "pastonly": BENCH / "stage2_pastonly" / REFIT / "mlp_focal"}
    a |= {f"ablation:{v}": BENCH / "stage2_ablation" / REFIT / f"mlp_{v}" for v in ABL}
    a |= {k: BENCH / "stage2" / T.PROP / k.split(":", 1)[1] for k in PAIRS}
    return a


T.arms = arms   # Book() reads the module-level name


def by_month(B, k):
    return {MON[m]: f"{T.average_precision_score(B.base[m]['ACCIDENT'], B.p[k, m]):.4f}" if (k, m) in B.p else "" for m in T.YMS}


def rows(B, labels, ref):
    out, cmp = [], T.compare(B, list(labels), ref, T.YMS)
    for k, lab in labels.items():
        if k not in cmp:
            continue
        o = cmp[k]
        out.append(dict(configuration=lab, **by_month(B, k), mean=f"{o['auprc']:.4f}", interval=f"{o['lo']:.4f}-{o['hi']:.4f}",
                        **{"difference vs reference": "" if k == ref else f"{-o['diff']:+.4f}",
                           "P(reference better)": "" if k == ref else f"{o['p_better']:.2f}"}))
    return pd.DataFrame(out)


def main():
    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    B = T.Book(); print("missing arm-months:", B.missing)
    ref = f"MLP + focal on the second fit of the proposed forecaster ({REFIT}), reference"
    s11 = rows(B, {REF: ref, **{f"ablation:{v}": n for v, n in ABL.items()}}, REF)
    s11 = pd.concat([s11, rows(B, {"clf:two_stage_mlp": PAIRS["clf:two_stage_mlp"], "clf:mlp_focal_two_stage": PAIRS["clf:mlp_focal_two_stage"]}, "clf:mlp_focal_two_stage"),
                     rows(B, {"clf:gbdt_one_stage": PAIRS["clf:gbdt_one_stage"], "clf:gbdt_focal": PAIRS["clf:gbdt_focal"]}, "clf:gbdt_focal")], ignore_index=True)
    s12 = rows(B, {REF: "crash rates of training rows out-of-fold across the training blocks (reference)",
                   "pastonly": "crash rates of training rows from earlier calendar months only"}, REF)
    for name, t, title in (("tableS11_loss_ablation", s11, "Table S11. Loss ablation of the proposed classifier (only the loss changes); "
                                                           "existing focal / non-focal pairs of Table 2 below, each against its focal member"),
                           ("tableS12_past_only_crash_rates", s12, "Table S12. Crash-rate features of the training rows from earlier calendar months only")):
        t.to_csv(SUPP_DIR / f"{name}.csv", index=False)
        (SUPP_DIR / f"{name}.md").write_text(f"# {title}\n\nAUPRC by test month and five-month mean (95 % interval from resampling days).\n\n{mdtable(t)}\n")
        print(f"\n{title}\n{t.to_string(index=False)}")


if __name__ == "__main__":
    main()
