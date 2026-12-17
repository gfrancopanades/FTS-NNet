# FTS-NNet: Forecast-Then-Supervise Neural Network

Code and synthetic data for

> Franco-Panadés, G., Llatje, Ò., Pagès, L., Jofre-Roca, L. **FTS-NNet:
> Forecast-Then-Supervise Neural Network, a high spatiotemporal resolution
> two-stage deep learning framework for multi-day operational highway
> crash-affected condition prediction.** Manuscript under review, 2026.

FTS-NNet issues a map of exposure to crash-affected conditions for a motorway corridor 72 hours ahead, at 5-minute
and 1-km resolution (AP-7, kilometre posts 120–219, both directions), using only information available when the map
is issued, at least 72 h before each target interval:

1. **Stage 1** (GNN-GRU) forecasts 16 traffic quantities of every kilometre and 5-minute interval from calendar and
   special-mobility indicators, the 3-day weather forecast, static road geometry and the traffic history observed at
   least 72 h earlier: ten continuous ones (speed, flow, flow per lane, heavy-vehicle share, flow over capacity, speed
   variability, upstream and downstream shockwaves, deficit below the speed limit, speed drop to the next two
   downstream posts), five probabilities (three congestion definitions, a deceleration shock, a queue tail) and the
   10th-percentile speed.
   A three-layer GRU with 192 units models each post's time series, two graph layers pass messages between adjacent
   kilometre posts of each carriageway, and a 16-dimensional embedding identifies each post; the hyperparameters come
   from a 30-trial Optuna search (`experiments/gnn_gru_t18.json`).
2. **Stage 2** (MLP with focal loss) scores each segment-interval from 150 variables: 107 covariates (calendar,
   weather, road geometry, special mobility, the 15 traffic-history variables and five empirical-Bayes crash rates)
   and 43 variables derived from the Stage-1 forecast.

**Label.** A segment-interval is positive when a logged crash-affectation stamp of the Catalan Traffic Authority lies
within ±15 min of it at the same kilometre and direction (`src/data/make_labels.py`); a check that trains on the raw
stamps instead is Table S5b.

**Crash rates.** Crash records enter only as the label and through the five empirical-Bayes crash-rate features. For
each test month they are estimated strictly from the training period before that month; each training row receives
rates estimated from the other four chronological training blocks, so a row's own label never enters its features
(`src/pipeline/ap7_data.py`, `add_oof_eb_priors`). Stage 1 receives no crash information.

**Evaluation.** Five rolling-origin test months, May to September 2025. For each month every model is trained on all
data from 2024-04-04 up to the month, split into five chronological blocks: settings are chosen on the last block,
the test score is the mean of five models, each fitted without one block, and the Stage-1 forecast of each training
row comes from the model that did not see its block.
Results are AUPRC, AUROC and lift (AUPRC over base rate) per month and as five-month means, with 95 % intervals and
paired comparisons from 1,000 day-resampling replicates, plus incident-level detection and coverage tiers.

## Repository layout

```
src/
  pipeline/    the experiments: data loading and features, Stage 1, Stage 2, benchmark arms, Tables 1-3, B.1, B.2, B.4
  analysis/    Table 4 and Figs. 1, 3-7, supplementary tables (S1-S12, B.3, Appendix D)
  models/      forecaster, classifier and end-to-end model classes of the benchmark
  data/        pre-processing, ±15-min label, static road geometry, synthetic-data generator
  evaluation/  plot style shared by the figures
scripts/       run_demo.sh (synthetic data), reproduce_paper.sh (every step of the paper, in order)
data/synthetic/  synthetic dataset with the study's schema (see its README)
experiments/   gnn_gru_t18.json (selected Stage-1 configuration), stage2_tuned_hyperparameters.csv (Table D.3a)
```

## Installation

Python 3.10, with the versions used for the paper:

```bash
git clone https://github.com/gfrancopanades/FTS-NNet.git
cd FTS-NNet
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs the CUDA 11.7 build of PyTorch 2.0.1; on a CPU-only machine install `torch==2.0.1`
instead. The networks of the paper were trained on GPUs; every script also runs on a CPU.

## Quick start on synthetic data

```bash
bash scripts/run_demo.sh          # or: sbatch scripts/run_demo.sh
```

The demo unpacks `data/synthetic/ap7_synthetic_5min.csv.gz` (10 kilometre posts, April 2024 to September 2025),
writes the synthetic road-geometry table, builds the ±15-min label and runs, for the May 2025 test month, the EB
hotspot (BL-C10), the proposed GNN-GRU → MLP + focal system, one direct arm (BL-E7) and one end-to-end arm (BL-E5),
with the Stage-1 and end-to-end networks trained for one epoch (`AP7_MAX_EPOCHS=1`); it takes about 75 minutes on
8 CPU cores. Outputs go to `runs/demo/`. The numbers describe the synthetic data only.

## Data availability

The AP-7 traffic, crash-affectation and weather records were provided by the Catalan Traffic Authority (Servei
Català de Trànsit) and are not redistributed. Researchers seeking access may contact the corresponding author
(gerard.franco@upc.edu); access can be arranged under the Catalan Traffic Authority's data-sharing conditions.

`data/synthetic/` holds a synthetic dataset with the same variables and schema; `src/data/make_synthetic_data.py`
regenerates it or builds larger versions (up to the full 100-post corridor).

## Input data

`src/data/initial_data_processing_5min_fund-propag.py` assembles the 5-minute × kilometre-post × direction input from
the raw operator files (speed, intensity propagated along each detector section with the fundamental diagram,
crash-affectation stamps, 1- and 3-day weather forecasts, special-mobility calendar, road geometry; file names in
`src/data_file_names.py`). Run from the repository root, it reads `data/processed/` and writes
`data/processed/CrashGNNLSTM_v1_vel-extinrix_int_geo_mob_wthr_5min_fund-propag-ltd_from_20240404_to_20251001.csv`.
Then

```bash
python src/data/make_labels.py --src data/processed/<assembled csv> --out-dir dades/label15   # ±15-min label, raw stamps, manifest
python src/data/build_static_road_geometry.py                                                 # static geometry (rows before 2024-04-04)
```

Every stage reads `$AP7_DATA_DIR/CrashGNNLSTM_v1_vel-extinrix_int_geo_mob_wthr_5min_fund-propag-ltd_from_20240404_to_20251001.csv`,
`crash_stamps_raw.parquet` and `static_road_geometry.parquet`.

## Reproducing the paper

`scripts/reproduce_paper.sh` runs every step in order (`DRY_RUN=1` prints the commands; `RUN_GPU` / `RUN_CPU` are
prefixes such as `srun --gres=gpu:1`). The steps, all in `src/pipeline/` unless stated:

| Step | Command | Output |
|---|---|---|
| network inputs of each month | `stage1_cache.py --test-ym M` | `runs/benchmark/cache/M` |
| proposed Stage 1: search | `stage1_search.py --init`, `--worker` (several in parallel), `--snapshot` | `search_gnn_gru/configs/gnn_gru_t18.json` (also in `experiments/`) |
| proposed Stage 1: forecast | `stage1_search.py --fit gnn_gru_t18 --test-ym M` (variants `_nolag`, `_2m`, `_lstm`; second fit `gnn_gru_t18_s3`) | `stage1/<name>/fold_M/s1_all.parquet` |
| frozen model (Table B.2) | the cache, `stage1_search.py --fit gnn_gru_t18` and Stage 2 (`mlp_focal`) with `--test-ym 20250509`: trained before 1 May 2025, scored on May-September | `fold_20250509` |
| benchmark forecasters | `stage1_train.py --pilot --arch A --test-ym 202505` for `geolstm`, `gnn_lstm`, `dcrnn`, `stgcn`, `graphwavenet`, `astgcn` (four settings each; `geolstm_nolag` uses the GeoLSTM pilot), then `stage1_train.py --arch A --test-ym M` for these, `geolstm_nolag` and `gnn_gru` (setting before the search, rerun); `stage1.py --arch historical_average --test-ym M`; `gnn_gru.py --test-ym M` (setting before the search) | `stage1/A/fold_M`, `base_runs/gnn_gru/fold_M` |
| Stage 2 on each forecast | `stage2.py --prep --s1 S --test-ym M`, `stage2.py --clf mlp_focal --s1 S --test-ym M`; for `gnn_gru_t18_2m`, `stage2_views.py --s1 gnn_gru_t18_2m --clf mlp_focal --scratch DIR --test-ym M` (both stages on the two months) | `stage2/S/mlp_focal/fold_M` |
| classifier swap | `stage2.py --clf C --test-ym M`; `stage2_views.py --clf C --test-ym M` (BL-C11, C13-C16, T2-T4) | `stage2/gnn_gru_t18/C/fold_M` |
| arms without Stage 1 | `stage2_views.py --view direct_hist\|direct_nohist --clf mlp_focal gbdt_one_stage --test-ym M` | BL-E7-E10 |
| real-time references, lead time | `stage2_views.py --view observed\|union\|lag0\|lag1\|…\|lag72 --clf mlp_focal --scratch DIR --test-ym M` | BL-E11, Table B.4 |
| EB hotspot | `hotspot.py --test-ym M` | BL-C10 |
| end-to-end networks | `end2end_crash_rates.py --test-ym M`, then `end2end.py --arm ARM --test-ym M` | BL-E0, E1, E3-E6, E12, E13 |
| checks on the second fit | `stage2.py --prep/--clf mlp_focal --s1 gnn_gru_t18_s3`; `stage2_views.py --view rawlabel --s1 gnn_gru_t18_s3 --clf mlp_focal --scratch DIR`; `src/analysis/loss_ablation.py`, `src/analysis/pastonly_crash_rates.py` | Tables S5b, S11, S12 |
| tables and figures | see below | `reports/` |

Tables S5b, S11 and S12 and BL-E13 refit the classifier, so they need the Stage-1 forecast of the training rows. The
paper ran them on a second fit of the proposed forecaster (same configuration, seed 3, `settings.REFIT`), because the
training-row forecasts of the reported fit were not kept after its runs; each is compared with that fit's own MLP + focal
result. This code keeps them for every fit, so the checks can also be run on the reported fit.

### Scripts behind each table and figure

| Paper | Script |
|---|---|
| Tables 1, 2, 3, B.1, B.2, B.4 | `src/pipeline/paper_tables.py` |
| Table 4, Fig. 5 (coverage tiers) | `src/analysis/coverage_tiers.py` |
| Fig. 1 | `src/analysis/fig1_horizon_resolution.py` |
| Fig. 3 (precision-recall curves) | `src/analysis/fig3_pr_curves.py` |
| Fig. 4 (risk map), Fig. 6 (reliability) | `src/analysis/make_figures.py` |
| Fig. 7, Tables S10a/S10b (grouped permutation importance) | `src/analysis/importance.py`, `importance_groups.py`, `fig_importance.py` |
| Tables S1-S4, S5a, S6-S9, B.3; Appendix D (all arms in one table) | `src/analysis/supplementary_analyses.py all` |
| Table S5b (training on the raw stamps) | `src/analysis/raw_label_check.py` |
| Tables S11, S12 | `src/analysis/refit_tables.py` |
| Appendix D (settings of every arm) | `src/analysis/hyperparameter_tables.py` |

Fig. 2 is a diagram. Tables go to `reports/tables/` (supplementary ones to `reports/tables/supplementary/`), figures
to `reports/figures/`.

## Benchmark identifiers

| Table 2 panel | Arms | Code |
|---|---|---|
| (a) Stage-1 forecaster swap, Stage 2 fixed (MLP + focal) | GNN-GRU (proposed), BL-F0 Historical Average, BL-F1 GeoLSTM, BL-F2 DCRNN, BL-F3 STGCN, BL-F4 Graph WaveNet, BL-F5 ASTGCN, BL-F7 GNN-LSTM, BL-F8 GeoLSTM without past traffic, GNN-GRU variants (LSTM cell, no past traffic, setting before the search) | `stage1*.py`, `src/models/benchmark_forecasters.py` |
| (b) Stage-2 classifier swap, Stage 1 fixed (GNN-GRU) | BL-C0 to BL-C9, BL-C11 to BL-C16, BL-T1 to BL-T5; BL-C10 EB hotspot | `stage2.py`, `stage2_views.py`, `hotspot.py`, `src/models/benchmark_classifiers*.py` |
| (c) No decomposition, 72-hour-admissible inputs only | BL-E7, BL-E8 (covariates + traffic ≥ 72 h), BL-E9, BL-E10 (covariates only), BL-E4, BL-E5, BL-E6, BL-E12 (end-to-end LSTM / Transformer) | `stage2_views.py`, `end2end.py`, `src/models/benchmark_end2end.py` |
| (d) Complete systems; real-time references | proposed, BL-E13 (GNN-GRU forecast → Transformer), BL-E11 (MLP + focal on measured traffic of the target interval), BL-E0, BL-E1, BL-E3 (end-to-end on measured traffic up to 5 min before the target) | `stage2_views.py`, `end2end.py` |

Every arm reads the same rows, the same five chronological blocks and the same negative-sampling rate. The Stage-2
classifiers choose, per month on the last training block, between the setting of Table D.3a (an Optuna search of 25
trials per classifier, 23-25 of them completed; BL-C11 has none; `experiments/stage2_tuned_hyperparameters.csv`) and
their default setting. The end-to-end networks receive
the five crash-rate features as inputs and are trained with the focal loss at the proposed classifier's default
setting (α = 0.25, γ = 2).

## Configuration

All locations are in `src/pipeline/settings.py`, each overridable by an environment variable:

| Variable | Default | Holds |
|---|---|---|
| `AP7_DATA_DIR` | `dades/label15` | labelled input CSV, raw crash stamps, static geometry |
| `AP7_RUN_ROOT` | `runs` | caches, forecasts, models and scores |
| `AP7_TABLES_DIR`, `AP7_FIGURES_DIR` | `reports/tables`, `reports/figures` | tables and figures |
| `AP7_SCT_FILE` | `dades/afectacions_accidents.csv` | the traffic authority's affectation log (Tables S1, S3) |
| `AP7_REFIT` | `gnn_gru_t18_s3` | second fit of the proposed forecaster (Tables S5b, S11, S12, BL-E13) |
| `AP7_MAX_EPOCHS` | unset | caps the epochs of the Stage-1 and end-to-end networks (demo) |
| `AP7_GEOMETRY_SRC` | `dades/hpc_export_v2_full_202208_202507` | source of `build_static_road_geometry.py` |

Run the pipeline with `PYTHONHASHSEED=0` (the Stage-2 negative subsample is seeded from a name).

## Licence

MIT (`LICENSE`).
