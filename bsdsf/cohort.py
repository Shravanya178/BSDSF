"""Cohort-level aggregation with uncertainty and small-cell suppression."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm

MIN_CELL = 5  # counts below this are suppressed in group-level output


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(1 - (1 - level) / 2)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def prevalence(flags: pd.DataFrame, labels: dict | None = None) -> pd.DataFrame:
    rows = []
    for c in flags:
        x = flags[c].dropna().astype(bool)
        k, n = int(x.sum()), len(x)
        lo, hi = wilson(k, n)
        rows.append((labels.get(c, c) if labels else c, k, n, 100 * k / n if n else np.nan, 100 * lo, 100 * hi))
    return pd.DataFrame(rows, columns=["item", "count", "n", "percent", "ci95_low", "ci95_high"])


def suppress(df: pd.DataFrame, count_col: str = "count") -> pd.DataFrame:
    out = df.copy()
    small = out[count_col] < MIN_CELL
    for c in out.columns:
        if c not in ("item", "group", "n"):
            out[c] = out[c].astype(object)
            out.loc[small, c] = f"<{MIN_CELL}"
    return out


def mean_ci(x: pd.Series) -> tuple[float, float, float]:
    x = x.dropna()
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return m, m - 1.96 * se, m + 1.96 * se
