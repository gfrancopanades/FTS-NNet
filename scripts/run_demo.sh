#!/bin/bash
#SBATCH --job-name=ftsnnet_demo
#SBATCH --output=demo_%j.log
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
# ============================================================================
# FTS-NNet end to end on the synthetic dataset (one test month, CPU)
# ============================================================================
# 1. unpack data/synthetic/ap7_synthetic_5min.csv.gz (10 kilometre posts, 2024-04-04 to 2025-09-30) and write the
#    synthetic static road-geometry table;
# 2. build the +-15-min label (src/data/make_labels.py);
# 3. for the May 2025 test month: the EB hotspot (BL-C10), the Stage-1 inputs, the proposed GNN-GRU forecaster with the
#    selected configuration (experiments/gnn_gru_t18.json), Stage 2 (BL-C5, MLP + focal loss), one direct arm
#    (BL-E7) and one end-to-end arm (BL-E5).
# The Stage-1 and end-to-end networks are trained for one epoch (AP7_MAX_EPOCHS=1) so the demo runs on a CPU; the
# numbers describe the synthetic data only. scripts/reproduce_paper.sh lists the full pipeline.
#
# Usage:   bash scripts/run_demo.sh   (from anywhere)   or   sbatch scripts/run_demo.sh   (from the repository root)
# ============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -d "$ROOT/src/pipeline" ] || ROOT="$SLURM_SUBMIT_DIR"      # sbatch runs a copy of this script
cd "$ROOT"
PY="${AP7_PYTHON:-python3}"
export AP7_DATA_DIR="${AP7_DATA_DIR:-$ROOT/dades/synthetic}"
export AP7_RUN_ROOT="${AP7_RUN_ROOT:-$ROOT/runs/demo}"
export AP7_TABLES_DIR="${AP7_TABLES_DIR:-$ROOT/reports/demo/tables}"
export AP7_FIGURES_DIR="${AP7_FIGURES_DIR:-$ROOT/reports/demo/figures}"
export AP7_MAX_EPOCHS="${AP7_MAX_EPOCHS:-1}"
export PYTHONHASHSEED=0
M="${DEMO_TEST_YM:-202505}"
FILE="CrashGNNLSTM_v1_vel-extinrix_int_geo_mob_wthr_5min_fund-propag-ltd_from_20240404_to_20251001.csv"
mkdir -p dades/raw "$AP7_DATA_DIR"

echo "### synthetic data"
if [ ! -f "dades/raw/$FILE" ]; then
    gunzip -c data/synthetic/ap7_synthetic_5min.csv.gz > "dades/raw/$FILE"
fi
"$PY" -m src.data.make_synthetic_data --geometry-only     # the corridor of the committed file
"$PY" src/data/make_labels.py --src "dades/raw/$FILE" --out-dir "$AP7_DATA_DIR" --no-check

cd src/pipeline
echo "### BL-C10 EB hotspot";                 "$PY" hotspot.py --test-ym "$M"
echo "### Stage-1 inputs";                     "$PY" stage1_cache.py --test-ym "$M"
echo "### Stage 1: GNN-GRU (selected setting)"; "$PY" stage1_search.py --fit gnn_gru_t18 --test-ym "$M"
echo "### Stage 2: MLP + focal loss";          "$PY" stage2.py --prep --test-ym "$M"
                                               "$PY" stage2.py --clf mlp_focal --test-ym "$M"
echo "### BL-E7: MLP + focal on covariates and past traffic, no forecast"
"$PY" stage2_views.py --view direct_hist --clf mlp_focal --test-ym "$M"
echo "### BL-E5: Transformer end to end, covariates only"
"$PY" end2end_crash_rates.py --test-ym "$M"
"$PY" end2end.py --arm e5_transformer_cov --test-ym "$M"

echo "### test-month AUPRC (synthetic data)"
"$PY" - <<EOF
import json, os
from pathlib import Path
R = Path(os.environ["AP7_RUN_ROOT"])
for name, p in (("GNN-GRU -> MLP + focal (proposed)", R / "benchmark/stage2/gnn_gru_t18/mlp_focal"),
                ("BL-E7 MLP + focal, past traffic", R / "benchmark/stage2_direct_hist/gnn_gru_t18/mlp_focal"),
                ("BL-E5 Transformer, covariates", R / "benchmark/e2e/e5_transformer_cov")):
    d = json.load(open(p / "fold_$M" / "done.json"))
    print(f"{name:40s} AUPRC {d['auprc']:.4f}  AUROC {d['auroc']:.3f}")
EOF
