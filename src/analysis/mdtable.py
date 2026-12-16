"""Markdown tables without the tabulate package."""
import numpy as np
import pandas as pd


def cell(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else (f"{v:.4g}" if abs(v) < 1e5 else f"{v:,.0f}")
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}" if abs(v) >= 1e4 else str(v)
    return str(v).replace("|", "/")


PLAIN = ("month", "ym", "year", "trial", "fold", "block", "id", "pk")


def mdtable(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    plain = [any(k in c.lower() for k in PLAIN) for c in cols]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) if pl and isinstance(v, (int, np.integer)) else cell(v) for v, pl in zip(row, plain)) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)
