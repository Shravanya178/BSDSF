"""BSSV construction: construct means of correctly coded items, normalisation and
scale-range gap, following the settled BSDSF scoring rules."""
from __future__ import annotations
import numpy as np
import pandas as pd

CONSTRUCTS = ["K", "A", "W", "B", "SE"]


def item_list(cfg: dict) -> list[str]:
    return [q for k in CONSTRUCTS for q in cfg["constructs"][k]["items"]]


def code_items(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lo, hi = cfg["scale"]["min"], cfg["scale"]["max"]
    X = df[item_list(cfg)].apply(pd.to_numeric, errors="coerce")
    bad = (X < lo) | (X > hi)
    if bad.any().any():
        raise ValueError(f"Out-of-range item values in {list(X.columns[bad.any()])}")
    for q in cfg.get("reverse_coded", []):
        X[q] = (lo + hi) - X[q]
    return X


def bssv(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return raw means S, normalised N = (S - min)/(max - min) and gap G = 1 - N."""
    X = code_items(df, cfg)
    lo, hi = cfg["scale"]["min"], cfg["scale"]["max"]
    frac = cfg.get("min_item_fraction", 1.0)
    out = pd.DataFrame(index=df.index)
    for k in CONSTRUCTS:
        cols = cfg["constructs"][k]["items"]
        answered = X[cols].notna().sum(axis=1)
        s = X[cols].mean(axis=1)
        s[answered < np.ceil(frac * len(cols))] = np.nan
        out[f"S_{k}"] = s
        out[f"N_{k}"] = (s - lo) / (hi - lo)
        out[f"G_{k}"] = 1 - out[f"N_{k}"]
    return out


def vector(scores: pd.DataFrame, kind: str = "S") -> pd.DataFrame:
    return scores[[f"{kind}_{k}" for k in CONSTRUCTS]].set_axis(CONSTRUCTS, axis=1)


def bcv(baseline: pd.DataFrame, followup: pd.DataFrame) -> pd.DataFrame:
    """Behaviour Change Vector: follow-up minus baseline, matched on index.
    Observed change only; it does not establish that any intervention caused it."""
    b, f = vector(baseline), vector(followup)
    common = b.index.intersection(f.index)
    return f.loc[common] - b.loc[common]
