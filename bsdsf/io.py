"""Input handling: instrument configuration, the tidy input schema and validation.

BSDSF reads one row per respondent in a *tidy* CSV/XLSX (schema: docs/DATA_SCHEMA.md):

  respondent_id                      optional; generated (R0001, ...) when absent
  Q9 ... Q40                         closed items, numeric on the configured scale (blank = missing)
  access_<domain>, control_<domain>,
  barriers_<barrier>                 category labels from config/instrument.yaml or their integer codes
  exposure_raw                       comma-separated list of ticked exposure sources
                                     (alternatively exposure_1 ... exposure_k as 0/1 columns)
  open_knowledge                     optional free text (open-ended item)
  any other column                   kept and usable as --group-col / --cluster-col

`prepare_form_export` converts a raw form export (columns starting "Q<n>.") into this
schema and drops every column that is not part of the instrument, so personal
identifiers (e-mail addresses, timestamps, names) never enter the analysis.
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "instrument.yaml"
CONSTRUCTS = ["K", "A", "W", "B", "SE"]


def load_config(path: str | Path | None = None) -> dict:
    with open(Path(path) if path else DEFAULT_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def item_columns(cfg: dict) -> list[str]:
    return [q for k in CONSTRUCTS for q in cfg["constructs"][k]["items"]]


def context_columns(cfg: dict) -> list[str]:
    ctx = cfg["context"]
    return [f"{kind}_{d}" for kind in ("access", "control", "barriers") for d in ctx[kind]["domains"]]


def exposure_columns(cfg: dict) -> list[str]:
    return [f"exposure_{i+1}" for i in range(len(cfg["context"]["exposure"]["sources"]))]


def schema_template(cfg: dict) -> pd.DataFrame:
    """Empty data frame with the columns BSDSF expects (write it out as a template)."""
    cols = ["respondent_id"] + item_columns(cfg) + context_columns(cfg) + ["exposure_raw", "open_knowledge"]
    return pd.DataFrame(columns=cols)


# ------------------------------------------------------------------ reading
def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path, keep_default_na=True)


def load_responses(path: str | Path, cfg: dict | None = None) -> pd.DataFrame:
    """Read a tidy input file and make sure it has a respondent_id."""
    cfg = cfg or load_config()
    df = read_table(path)
    if "respondent_id" not in df:
        df.insert(0, "respondent_id", [f"R{i+1:04d}" for i in range(len(df))])
    df["respondent_id"] = df["respondent_id"].astype(str)
    if "exposure_raw" not in df and all(c in df for c in exposure_columns(cfg)):
        df["exposure_raw"] = exposure_from_columns(df, cfg)
    return df


def exposure_from_columns(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Rebuild the comma-separated exposure answer from 0/1 columns (all blank -> missing)."""
    src = cfg["context"]["exposure"]["sources"]
    cols = exposure_columns(cfg)
    def f(row):
        if row[cols].isna().all():
            return np.nan
        return ", ".join(s for s, c in zip(src, cols) if row[c] == 1)
    return df.apply(f, axis=1)


# ------------------------------------------------------------------ validation
def validate_responses(df: pd.DataFrame, cfg: dict) -> dict:
    """Check the input against the schema. Returns a report; `ok` is False when the
    pipeline cannot run (missing required columns, out-of-range or unmapped values)."""
    lo, hi = cfg["scale"]["min"], cfg["scale"]["max"]
    rep = {"n_rows": int(len(df)), "errors": [], "warnings": []}
    items = item_columns(cfg)
    miss = [c for c in items if c not in df]
    if miss:
        rep["errors"].append(f"missing item columns: {miss}")
    for c in [c for c in items if c in df]:
        x = pd.to_numeric(df[c], errors="coerce")
        nonnum = df[c].notna() & x.isna()
        if nonnum.any():
            rep["errors"].append(f"{c}: {int(nonnum.sum())} non-numeric value(s)")
        bad = (x < lo) | (x > hi)
        if bad.any():
            rep["errors"].append(f"{c}: {int(bad.sum())} value(s) outside {lo}-{hi}")
    ctx = cfg["context"]
    for kind in ("access", "control", "barriers"):
        coding = ctx[kind]["coding"]
        codes = {v for v in coding.values() if v is not None}
        for d in ctx[kind]["domains"]:
            col = f"{kind}_{d}"
            if col not in df:
                rep["warnings"].append(f"{col} absent: treated as missing (context patterns report insufficient information)")
                continue
            for v in df[col].dropna().unique():
                if str(v).strip() == "" or str(v).strip() in coding:
                    continue
                try:
                    if float(v) in codes:
                        continue
                except ValueError:
                    pass
                rep["errors"].append(f"{col}: unmapped category {v!r} (allowed: {list(coding)})")
    if "exposure_raw" not in df:
        rep["warnings"].append("exposure_raw absent: exposure treated as missing")
    else:
        known = set(ctx["exposure"]["sources"]) | {ctx["exposure"].get("none_option", "None")}
        seen = {t.strip() for s in df["exposure_raw"].dropna().astype(str) for t in s.split(", ") if t.strip()}
        unknown = sorted(seen - known)
        if unknown:
            rep["warnings"].append(f"exposure_raw: unrecognised source label(s) ignored: {unknown[:10]}")
    if "respondent_id" in df and df["respondent_id"].duplicated().any():
        rep["errors"].append("respondent_id is not unique")
    if "open_knowledge" not in df:
        rep["warnings"].append("open_knowledge absent: qualitative first pass skipped")
    if len(df) < 30:
        rep["warnings"].append("fewer than 30 rows: calibration, reliability and CFA estimates will be unstable")
    present = [c for c in items if c in df]
    if present:
        rep["missing_item_cells"] = int(df[present].isna().sum().sum())
    rep["ok"] = not rep["errors"]
    return rep


# ------------------------------------------------------------------ form export adapter
def _qnum(col: str) -> str | None:
    m = re.match(r"\s*(Q\d+)\.", str(col))
    return m.group(1) if m else None


def prepare_form_export(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Convert a raw form export into the tidy schema.

    Expects question columns named "Q<n>. ..." and grid columns "Q<n>. ... [Row label]".
    Only instrument items, context grids, exposure, the open-ended item and the configured
    background questions are kept; every other column is dropped."""
    out = pd.DataFrame(index=raw.index)
    ctx = cfg["context"]
    grid = {ctx[k]["question"]: (k, ctx[k]["domains"]) for k in ("access", "control", "barriers")}
    items = set(item_columns(cfg))
    background = cfg.get("background", {})
    for col in raw.columns:
        name, q = str(col), _qnum(col)
        if q is None:
            continue  # not a question column (e-mail, timestamp, ...): dropped
        if q in grid:
            kind, domains = grid[q]
            label = name[name.find("[") + 1: name.rfind("]")].strip()
            for key, prefix in domains.items():
                if label.lower().startswith(prefix.lower()):
                    out[f"{kind}_{key}"] = raw[col]
                    break
            else:
                raise ValueError(f"Unmapped grid column: {name}")
        elif q in items:
            out[q] = raw[col]
        elif q == ctx["exposure"]["question"]:
            out["exposure_raw"] = raw[col]
        elif q == cfg.get("open_ended_knowledge"):
            out["open_knowledge"] = raw[col]
        elif q in background:
            out[background[q]] = raw[col]
    out.insert(0, "respondent_id", [f"R{i+1:04d}" for i in range(len(out))])
    return out
