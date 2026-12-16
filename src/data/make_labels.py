#!/usr/bin/env python3
"""Build the pipeline's input file: the assembled 5-min CSV with the ±15-min crash label.

A crash stamp is a logged SCT crash-affectation record at one kilometre post, direction and 5-min interval. A
segment-interval is labelled 1 when a stamp lies within ±15 min of it at the same kilometre and direction.
Steps:
  1. read the assembled 5-min CSV;
  2. collapse duplicate (via, sen, pk, dat) rows (dedup_segment_intervals: keep the row with ACCIDENT = 1, else the
     one with the higher intTot). The widening below is a window over consecutive rows, so duplicates go first;
  3. widen ACCIDENT: per (via, sen, pk), the maximum over 7 consecutive 5-min rows centred on each row (±3 steps);
  4. write the CSV (same name, format and columns) to --out-dir, the raw crash stamps (crash_stamps_raw.parquet: incident
     reconstruction and the raw-stamp check of Table S5b) and label15_manifest.json with the counts.
For the real data the run fails unless June 2025 gives 828 distinct stamps widened to 3,241 positive intervals
(--no-check skips this, for the synthetic data).

usage: python src/data/make_labels.py --src <assembled csv> --out-dir dades/label15 [--no-check]     (settings.DATA_DIR)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

LOC = ["via", "sen", "pk"]
STAMP_COLS = ["via", "sen", "pk", "dat", "C_NIVELL_AFECTACIO",
              "F_TEMPS_AFECTACIO", "F_LONG_AFECTACIO"]
EXPECTED_JUNE = {"stamps": 828, "positives": 3241}


def dedup_segment_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (via, sen, pk, dat). The raw file carries some segment-intervals twice, with identical speed, label
    and geometry but different intTot / intP (two intensity series mapped to one location). Keep one real row per key,
    no averaging: the row with ACCIDENT = 1, so no crash label is dropped, else the one with the higher intTot.
    Returns the frame in (via, sen, pk, dat) order."""
    keys = [c for c in (*LOC, "dat") if c in df.columns]
    pref = [c for c in ("ACCIDENT", "intTot") if c in df.columns]
    n = len(df)
    df = (df.sort_values(keys + pref, ascending=[True] * len(keys) + [False] * len(pref), kind="stable")
            .drop_duplicates(keys, keep="first").reset_index(drop=True))
    print(f"[dedup] {n:,} -> {len(df):,} rows ({n - len(df):,} duplicate segment-intervals removed)")
    return df


def md5(path: str, block: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def june_counts(df: pd.DataFrame, col: str) -> int:
    d = df["dat"].str.slice(0, 7) == "2025-06"
    return int((df.loc[d, col] == 1).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--minutes", type=int, default=15)
    ap.add_argument("--step-min", type=int, default=5)
    ap.add_argument("--no-check", action="store_true", help="skip the June 2025 count check (synthetic data)")
    a = ap.parse_args()

    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    out_csv = os.path.join(a.out_dir, os.path.basename(a.src))
    if os.path.abspath(out_csv) == os.path.abspath(a.src):
        sys.exit("refusing to overwrite the source file")

    print(f"[read] {a.src}")
    df = pd.read_csv(a.src, sep=";", decimal=".", encoding="latin-1")
    cols = list(df.columns)
    n_in = len(df)
    print(f"[read] {n_in:,} rows x {len(cols)} columns ({time.time() - t0:.0f} s)")
    raw_rows_june = june_counts(df, "ACCIDENT")

    df = dedup_segment_intervals(df)                    # (via, sen, pk, dat) order
    n_dedup = len(df)

    raw = df["ACCIDENT"].fillna(0).astype(float)
    n_steps = max(1, a.minutes // a.step_min)
    window = 2 * n_steps + 1
    wide = (raw.groupby([df[c] for c in LOC], sort=False)
               .transform(lambda s: s.rolling(window, center=True, min_periods=1).max()))
    df["ACCIDENT"] = wide.astype(float)

    stamps = df.loc[raw.values == 1, STAMP_COLS].copy()
    df_june_raw = int(((df["dat"].str.slice(0, 7) == "2025-06") & (raw.values == 1)).sum())
    df_june_wide = june_counts(df, "ACCIDENT")
    print(f"[label] ±{a.minutes} min = {window} rows; positives {int((raw == 1).sum()):,} -> "
          f"{int((df['ACCIDENT'] == 1).sum()):,}; June 2025 {df_june_raw} -> {df_june_wide}")

    print(f"[write] {out_csv}")
    df[cols].to_csv(out_csv, sep=";", decimal=".", encoding="latin-1", index=False)
    stamps.to_parquet(os.path.join(a.out_dir, "crash_stamps_raw.parquet"), index=False)

    man = {
        "source": a.src, "source_md5": md5(a.src), "output": out_csv,
        "label_minutes": a.minutes, "window_rows": window,
        "rows_in": n_in, "rows_after_dedup": n_dedup, "duplicates_removed": n_in - n_dedup,
        "positives_raw": int((raw == 1).sum()), "positives_widened": int((df["ACCIDENT"] == 1).sum()),
        "june2025_raw_accident_rows_before_dedup": raw_rows_june,
        "june2025_stamps": df_june_raw, "june2025_positives": df_june_wide,
        "expected_june2025": EXPECTED_JUNE, "seconds": round(time.time() - t0),
    }
    with open(os.path.join(a.out_dir, "label15_manifest.json"), "w") as f:
        json.dump(man, f, indent=2)
    print(json.dumps(man, indent=2))

    if a.no_check:                      # other data (e.g. the synthetic file): no reference counts
        print("[check] skipped (--no-check)")
        return 0
    ok = (df_june_raw == EXPECTED_JUNE["stamps"] and df_june_wide == EXPECTED_JUNE["positives"])
    print("[check] June 2025 gives the expected counts:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
