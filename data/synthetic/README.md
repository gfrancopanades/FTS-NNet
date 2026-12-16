# Synthetic dataset

`ap7_synthetic_5min.csv.gz` is a **synthetic** stand-in for the AP-7 corridor
data used in the paper. It has the same 39 columns, types, separator (`;`) and
row layout as the assembled 5-minute input, so every stage of the pipeline runs
on it unchanged. The real traffic, crash and weather records belong to the
Catalan Traffic Authority and are not redistributed (see the main README,
"Data availability").

**No value in this file comes from the real data.** Road geometry is drawn
from the summary statistics in Table A.2 of the paper. Traffic, weather
forecasts and crashes come from simple parametric processes
(`src/data/make_synthetic_data.py`). Any model trained on this file learns
the synthetic generator, not the AP-7, so its scores say nothing about the
paper's results.

| | Committed file | Real data (paper) |
|---|---|---|
| Kilometre posts | 150–159 (10) | 120–219 (100) |
| Directions | 2 | 2 |
| Period | 2024-04-04 to 2025-09-30 | 2024-04-04 to 2025-09-30 |
| Segment-intervals | 3,139,200 | 31,392,200 (de-duplicated) |
| Crash-stamped intervals | 1,638 (0.052 %) | 17,882 (0.057 %) |
| Positives after the ±15-min widening | 6,632 (0.211 %) | 73,525 (0.234 %) |

The period is the paper's whole record: the training data start on
2024-04-04 and the test months are May to September 2025. The real counts are
those `src/data/make_labels.py` reports for the full record.

```bash
python -m src.data.make_synthetic_data --out data/synthetic/ap7_synthetic_5min.csv.gz   # the committed file
python -m src.data.make_synthetic_data --pk-min 120 --pk-max 219                        # the full corridor, about 5 GB
```

The generator is deterministic (seed 2025). Without `--out` it writes
`dades/raw/CrashGNNLSTM_v1_vel-extinrix_int_geo_mob_wthr_5min_fund-propag-ltd_from_20240404_to_20251001.csv`,
the file name of the assembled input (for the real data,
`src/data/initial_data_processing_5min_fund-propag.py` writes it to `data/processed/`);
`src/data/make_labels.py --src` reads either. Each run also writes
the synthetic static road-geometry table (`--geometry`, default
`$AP7_DATA_DIR/static_road_geometry.parquet`); `--geometry-only` writes just
that table. `scripts/run_demo.sh` unpacks the committed file, writes the
geometry table and builds the label with
`make_labels.py --no-check` (the June 2025 count check applies to the real data
only).

## Schema

One row per directional kilometre-post segment and 5-minute interval.

| Column | Type | Unit | Description |
|---|---|---|---|
| `dat` | str | local time | Interval start, `YYYY-MM-DD HH:MM:SS` |
| `via` | str | | Highway (`AP-7`) |
| `pk` | int | km | Kilometre post: lower bound of the 1-km segment |
| `sen` | str | | Direction: `dec` = south–north (coded 0), `cre` = north–south (coded 1), as in Table A.5 |
| `anyo`, `mes`, `dia` | int | | Year, month, day |
| `diaSem` | int | | Day of week, 0 = Monday |
| `hor`, `5min` | int | | Hour of day; minute of the hour (0, 5, …, 55) |
| `1d_fcst_*`, `3d_fcst_*` | float | | Weather forecast issued 1 or 3 days ahead, held constant within each hour: `temperature_2m` (°C), `precipitation` (mm), `snowfall` (cm), `cloud_cover` (%), `wind_speed_10m` and `wind_gusts_10m` (km/h) |
| `1d_fcst_rain_binary`, `3d_fcst_rain_binary` | int | | 1 if forecast precipitation ≥ 0.1 mm |
| `mean_speed` | int | km/h | Mean speed |
| `speed_imputation` | int | | 1 if `mean_speed` was imputed |
| `car` | int | | Number of lanes |
| `intensity_imputation` | int | | 1 if the intensities were imputed |
| `intTot` | int | veh / 5 min | Total intensity |
| `intP` | int | veh / 5 min | Heavy-vehicle intensity |
| `ACCIDENT` | float | | 1 at a logged crash stamp (before `make_labels.py` widens it by ±15 min) |
| `C_NIVELL_AFECTACIO` | float | | Affectation level at the stamp (0 = none, 1–5) |
| `F_TEMPS_AFECTACIO` | float | h | Affectation duration |
| `F_LONG_AFECTACIO` | float | km | Affectation length |
| `mob_esp` | float | | Special-mobility calendar flag (public holidays and holiday exit days) |
| `ang_curv` | float | deg | Trajectory curvature |
| `ang_pend_pos`, `ang_pend_neg` | float | deg | Positive and negative slope |
| `segment` | int | | Road-section identifier grouping consecutive posts |

The models use only the 3-day weather forecast; the 1-day columns exist in
the file but no model uses them.

## How the synthetic processes work

* **Traffic.** Demand follows weekday peaks (08:00 and 18:00, asymmetric by
  direction), a broad weekend profile, a summer uplift and the holiday
  calendar. Speed falls as intensity approaches lane capacity, and congestion
  spreads to neighbouring posts and persists over time. Heavy-vehicle share
  rises at night and falls at weekends.
* **Weather.** A hidden hourly series (seasonal and diurnal temperature, a
  two-state rain process, cloud and wind). The 1-day and 3-day forecasts are
  noisy copies of it; the 3-day copy is noisier and misses more rain events.
* **Crashes.** Onsets are rare events whose hazard rises with congestion,
  rain and curvature. Each onset creates an affectation of 1–4 posts upstream
  lasting 15–90 minutes that slows the traffic there. The affectation is logged
  as crash stamps (`ACCIDENT` = 1 and the `*_AFECTACIO` fields) every 15
  minutes at each affected post, as in the real record, and
  `src/data/make_labels.py` widens the stamps by ±15 minutes exactly as for
  the real data.
* **Road geometry.** The static road-geometry table
  (`static_road_geometry.parquet`, the columns of
  `src/data/build_static_road_geometry.py`) is drawn per post and direction
  from the same corridor description.
