"""Contextual profile C_s. Fields are kept separate, typed and direction-aware.
They are never summed into one context or barrier score."""
from __future__ import annotations
import numpy as np
import pandas as pd


def _encode(v, coding: dict):
    """Category label -> code. Integer codes already on the configured coding are accepted.
    Blank -> missing (NaN), never 0. Anything else -> 'UNMAPPED'."""
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
        return np.nan
    s = str(v).strip()
    if s in coding:
        c = coding[s]
        return np.nan if c is None else c
    try:
        f = float(s)
        if f in {c for c in coding.values() if c is not None}:
            return f
    except ValueError:
        pass
    return "UNMAPPED"


def encode_context(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ctx = cfg["context"]
    out = pd.DataFrame(index=df.index)
    for kind in ("access", "control", "barriers"):
        coding = ctx[kind]["coding"]
        for key in ctx[kind]["domains"]:
            col = f"{kind}_{key}"
            if col not in df:
                out[col] = np.nan  # not collected: missing information
                continue
            vals = df[col].map(lambda v: _encode(v, coding))
            if (vals == "UNMAPPED").any():
                raise ValueError(f"Unmapped category in {col}: {set(df[col][vals == 'UNMAPPED'])}")
            out[col] = pd.to_numeric(vals, errors="coerce")
    # A missing or blank exposure answer is unknown, not "no exposure": all
    # exposure fields stay missing (NaN) for that respondent.
    raw = df["exposure_raw"] if "exposure_raw" in df else pd.Series(np.nan, index=df.index)
    answered = raw.notna() & (raw.fillna("").astype(str).str.strip() != "")
    for i, src in enumerate(ctx["exposure"]["sources"]):
        sel = raw.fillna("").astype(str).map(lambda s: src in [t.strip() for t in s.split(", ")])
        out[f"exposure_{i+1}"] = sel.astype(float).where(answered)
    cols = [f"exposure_{i+1}" for i in range(len(ctx["exposure"]["sources"]))]
    # An explicit "None" option means no reported exposure (all sources 0);
    # "None" ticked together with a source keeps the sources and sets an inconsistency flag.
    none_label = ctx["exposure"].get("none_option", "None")
    has_none = raw.fillna("").astype(str).map(lambda s: none_label in [t.strip() for t in s.split(", ")])
    out["exposure_none_with_source_flag"] = (has_none & (out[cols].fillna(0).sum(axis=1) > 0)).astype(float).where(answered)
    out["exposure_count"] = out[cols].sum(axis=1, min_count=1).where(answered)
    return out


def exposure_labels(cfg: dict) -> dict:
    return {f"exposure_{i+1}": s for i, s in enumerate(cfg["context"]["exposure"]["sources"])}
