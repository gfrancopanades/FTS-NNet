#!/bin/bash
# ============================================================================
# Every step of the paper, in order (README, "Reproducing the paper")
# ============================================================================
# Needs the labelled corridor data, the raw crash stamps and the static road geometry in $AP7_DATA_DIR
# (src/data/make_labels.py, src/data/build_static_road_geometry.py); Tables S1 and S3 also read the Catalan Traffic
# Authority's affectation log ($AP7_SCT_FILE). scripts/run_demo.sh runs the core chain on the synthetic data.
#
#   bash scripts/reproduce_paper.sh [inputs|stage1|stage2|views|e2e|checks|tables|all]
#   DRY_RUN=1 bash scripts/reproduce_paper.sh all          # print the commands only
#
# RUN_GPU and RUN_CPU prefix every command that trains a network or not, e.g.
#   RUN_GPU="srun --gres=gpu:1 --mem=160G" RUN_CPU="srun --mem=120G" bash scripts/reproduce_paper.sh all
# The steps of one stage are independent across months and arms and can be submitted in parallel instead.
# Memory: about 110-170 GB per month for the full corridor.
# ============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/src/pipeline"
export PYTHONHASHSEED=0
PY="${AP7_PYTHON:-python3}"
WHAT="${1:-all}"
MONTHS="202505 202506 202507 202508 202509"
FROZEN=20250509                           # pseudo-month: the model trained before 1 May 2025, scored on May-September (Table B.2)
REFIT="${AP7_REFIT:-gnn_gru_t18_s3}"
SCRATCH="${AP7_SCRATCH:-$ROOT/runs/scratch}"

gpu() { if [ "${DRY_RUN:-0}" = "1" ]; then echo "${RUN_GPU:-} $PY $*"; else ${RUN_GPU:-} "$PY" "$@"; fi; }
cpu() { if [ "${DRY_RUN:-0}" = "1" ]; then echo "${RUN_CPU:-} $PY $*"; else ${RUN_CPU:-} "$PY" "$@"; fi; }
want() { [ "$WHAT" = "all" ] || [ "$WHAT" = "$1" ]; }

if want inputs; then                      # network inputs of each month, EB hotspot (BL-C10)
    for M in $MONTHS; do cpu stage1_cache.py --test-ym "$M"; cpu hotspot.py --test-ym "$M"; done
    cpu stage1_cache.py --test-ym "$FROZEN"
fi

if want stage1; then
    # proposed forecaster: 30-trial search on the data before 2025-05-01 (its result is experiments/gnn_gru_t18.json;
    # skip these three lines to use it)
    gpu stage1_search.py --init; gpu stage1_search.py --worker; gpu stage1_search.py --snapshot
    for M in $MONTHS; do
        for S in gnn_gru_t18 gnn_gru_t18_nolag gnn_gru_t18_2m gnn_gru_t18_lstm "$REFIT"; do gpu stage1_search.py --fit "$S" --test-ym "$M"; done
    done
    gpu stage1_search.py --fit gnn_gru_t18 --test-ym "$FROZEN"
    # benchmark forecasters (Table 2(a)): pilot on May 2025 training data, then the five months
    for A in geolstm gnn_lstm dcrnn stgcn graphwavenet astgcn; do gpu stage1_train.py --pilot --arch "$A" --test-ym 202505; done
    for M in $MONTHS; do
        for A in geolstm geolstm_nolag gnn_lstm dcrnn stgcn graphwavenet astgcn gnn_gru; do gpu stage1_train.py --arch "$A" --test-ym "$M"; done
        cpu stage1.py --arch historical_average --test-ym "$M"
        gpu gnn_gru.py --test-ym "$M"          # GNN-GRU at its setting before the search
    done
fi

if want stage2; then
    cpu stage2.py --prep --s1 gnn_gru_t18 --test-ym "$FROZEN"; cpu stage2.py --clf mlp_focal --s1 gnn_gru_t18 --test-ym "$FROZEN"
    for M in $MONTHS; do
        for S in gnn_gru_t18 geolstm geolstm_nolag gnn_lstm dcrnn stgcn graphwavenet astgcn historical_average \
                 gnn_gru_t18_lstm gnn_gru_t18_nolag gnn_gru_saved gnn_gru "$REFIT"; do
            cpu stage2.py --prep --s1 "$S" --test-ym "$M"; cpu stage2.py --clf mlp_focal --s1 "$S" --test-ym "$M"
        done
        # two training months (Table 3): the forecast's own block ids restrict Stage 2 to the same two months
        cpu stage2_views.py --s1 gnn_gru_t18_2m --clf mlp_focal --scratch "$SCRATCH" --test-ym "$M"
        # classifier swap on the proposed forecast (Table 2(b))
        for C in logreg random_forest xgb_smote balanced_bagging_xgb two_stage_mlp gbdt_one_stage gbdt_two_stage \
                 mlp_focal_two_stage gbdt_mlp_supervisor mlp_gated gbdt_prox gbdt_focal; do
            cpu stage2.py --clf "$C" --test-ym "$M"
        done
        for C in logreg_pk_effects mlp_ctx mlp_prox mlp_devres gbdt_cascade gbdt_resid gbdt_mono gbdt_block; do
            cpu stage2_views.py --clf "$C" --test-ym "$M"
        done
    done
fi

if want views; then                       # arms without Stage 1 (BL-E7-E10), real-time references (BL-E11), lead time (Table B.4)
    for M in $MONTHS; do
        for V in direct_hist direct_nohist; do cpu stage2_views.py --view "$V" --clf mlp_focal gbdt_one_stage --test-ym "$M"; done
        for V in observed union lag0 lag1 lag3 lag8 lag24 lag48 lag72; do
            cpu stage2_views.py --view "$V" --clf mlp_focal --scratch "$SCRATCH" --test-ym "$M"
        done
    done
fi

if want e2e; then                         # end-to-end networks (Table 2(c)-(d))
    for M in $MONTHS; do
        cpu end2end_crash_rates.py --test-ym "$M"
        for ARM in e4_lstm_cov e5_transformer_cov e6_lstm_lag e12_transformer_lag e13_transformer_fcst e0_transformer_obs e1_msgnn_obs e3_lstm_obs; do
            gpu end2end.py --arm "$ARM" --test-ym "$M"
        done
    done
fi

if want checks; then                      # checks on the second fit of the proposed forecaster (Tables S5b, S11, S12)
    for M in $MONTHS; do
        cpu stage2_views.py --view rawlabel --s1 "$REFIT" --clf mlp_focal --scratch "$SCRATCH" --test-ym "$M"
        cpu ../analysis/loss_ablation.py --test-ym "$M"
        cpu ../analysis/pastonly_crash_rates.py --test-ym "$M"
    done
fi

if want tables; then
    cpu paper_tables.py                               # Tables 1, 2, 3, B.1, B.2, B.4
    cd ../analysis
    cpu coverage_tiers.py                             # Table 4, Fig. 5
    cpu fig1_horizon_resolution.py                    # Fig. 1
    cpu fig3_pr_curves.py                             # Fig. 3
    cpu make_figures.py                               # Figs. 4 and 6
    cpu importance.py; cpu importance_groups.py; cpu fig_importance.py    # Tables S10a/S10b, Fig. 7
    cpu supplementary_analyses.py all                 # Tables S1-S4, S5a, S6-S9, B.3, Appendix D
    cpu raw_label_check.py                            # Table S5b
    cpu refit_tables.py                               # Tables S11, S12
    cpu hyperparameter_tables.py                      # Appendix D
fi
