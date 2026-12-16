"""Locations of the input data and of every run; each can be moved with an environment variable.

AP7_DATA_DIR   the assembled 5-min input with the ±15-min crash label, the raw crash stamps and the static
               road geometry (written by src/data/make_labels.py and src/data/build_static_road_geometry.py)
AP7_RUN_ROOT   every cache, model, forecast and score
AP7_TABLES_DIR, AP7_FIGURES_DIR   the paper's tables and figures
AP7_SCT_FILE   optional: the Catalan Traffic Authority's accident file (incident attributes of Tables S1, S3)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))          # the model classes: src.models.*

DATA_FILE = "CrashGNNLSTM_v1_vel-extinrix_int_geo_mob_wthr_5min_fund-propag-ltd_from_20240404_to_20251001.csv"
DATA_DIR = Path(os.environ.get("AP7_DATA_DIR", REPO / "dades" / "label15"))
RUN_ROOT = Path(os.environ.get("AP7_RUN_ROOT", REPO / "runs"))
BENCH = RUN_ROOT / "benchmark"      # cache, Stage-1 forecasts, Stage-2 and end-to-end scores
BASE = RUN_ROOT / "base_runs"       # GNN-GRU at its setting before the search (gnn_gru.py) and the EB hotspot (BL-C10, hotspot.py)
TABLES_DIR = Path(os.environ.get("AP7_TABLES_DIR", REPO / "reports" / "tables"))
FIGURES_DIR = Path(os.environ.get("AP7_FIGURES_DIR", REPO / "reports" / "figures"))
SUPP_DIR = TABLES_DIR / "supplementary"   # supplementary analyses (Tables S1-S12, B.3, D.1-D.4) and their markdown summaries
SCT_FILE = Path(os.environ.get("AP7_SCT_FILE", REPO / "dades" / "afectacions_accidents.csv"))
STAGE2_TUNED = REPO / "experiments" / "stage2_tuned_hyperparameters.csv"   # the 'tuned' candidate of each Stage-2 classifier
# Tables S5b, S11, S12 and BL-E13 need the Stage-1 forecast of the TRAINING rows. They read a second fit of the proposed
# forecaster (same configuration, seed 3: stage1_search.py --fit gnn_gru_t18_s3), whose own Stage-2 result is their reference.
REFIT = os.environ.get("AP7_REFIT", "gnn_gru_t18_s3")
# AP7_MAX_EPOCHS caps the epochs of the Stage-1 and end-to-end networks (demo on the synthetic data, scripts/run_demo.sh);
# unset = the paper's. The Stage-2 classifiers keep their own early stopping.
MAX_EPOCHS = int(os.environ.get("AP7_MAX_EPOCHS", "0"))


def epochs(n: int) -> int:
    return min(n, MAX_EPOCHS) if MAX_EPOCHS > 0 else n
