"""Generate a SYNTHETIC demonstration dataset in the BSDSF input schema.

The generator is NOT fitted to, derived from or calibrated on any real survey. Every
parameter below is an arbitrary illustrative choice made so that the pipeline has
plausible-looking input to run on. Results computed from this file say nothing about
any real population and must never be reported as findings.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .io import load_config, item_columns, CONSTRUCTS

# Arbitrary illustrative parameters (not estimated from data).
LATENT_MEAN = {"K": 0.0, "A": 0.4, "W": 0.2, "B": -0.2, "SE": 0.0}
LATENT_CORR = 0.45          # common correlation among the five latent constructs
LOADING = 0.75              # item loading on its construct
ITEM_THRESHOLDS = [-1.8, -1.1, -0.4, 0.4, 1.2]  # cut points mapping a latent item response to 0..5
P_MISSING_ITEM = 0.01
OPEN_TEXT = [
    "Using resources wisely so future generations can meet their needs",
    "Protecting the environment and reducing pollution",
    "Reducing waste, reusing and recycling",
    "Balancing environmental, social and economic needs",
    "Living in a way that does not harm nature",
    "Saving energy and water in daily life",
    "not sure",
    "",
]


def generate(n: int = 300, seed: int = 12345, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    k = len(CONSTRUCTS)
    C = np.full((k, k), LATENT_CORR); np.fill_diagonal(C, 1.0)
    eta = rng.multivariate_normal([LATENT_MEAN[c] for c in CONSTRUCTS], C, size=n)
    df = pd.DataFrame({"respondent_id": [f"SYN{i+1:04d}" for i in range(n)],
                       "data_origin": "SYNTHETIC - not real survey data"})
    for j, c in enumerate(CONSTRUCTS):
        for q in cfg["constructs"][c]["items"]:
            y = LOADING * eta[:, j] + np.sqrt(1 - LOADING ** 2) * rng.standard_normal(n)
            v = np.digitize(y, ITEM_THRESHOLDS).astype(float)
            v[rng.random(n) < P_MISSING_ITEM] = np.nan
            df[q] = v
    ctx = cfg["context"]
    site = rng.choice(["Site A", "Site B", "Site C"], size=n, p=[0.5, 0.3, 0.2])
    df["site"] = site
    site_shift = {"Site A": 0.0, "Site B": -0.6, "Site C": 0.4}
    shift = np.array([site_shift[s] for s in site])
    for kind, base in (("access", 1.8), ("control", 1.9)):
        labels = list(ctx[kind]["coding"])
        for d in ctx[kind]["domains"]:
            v = np.clip(np.round(base + shift + 0.3 * eta[:, CONSTRUCTS.index("SE")] + rng.normal(0, 0.9, n)), 0, len(labels) - 1)
            col = [labels[int(x)] for x in v]
            df[f"{kind}_{d}"] = [None if rng.random() < 0.02 else c for c in col]
    blabels = [l for l, c in ctx["barriers"]["coding"].items() if c is not None]
    for d in ctx["barriers"]["domains"]:
        v = np.clip(np.round(1.6 - 0.5 * shift + rng.normal(0, 1.2, n)), 0, len(blabels) - 1)
        df[f"barriers_{d}"] = ["Not applicable" if rng.random() < 0.04 else blabels[int(x)] for x in v]
    src = ctx["exposure"]["sources"]
    p_src = np.linspace(0.45, 0.05, len(src))
    exp = []
    for i in range(n):
        if rng.random() < 0.03:
            exp.append(None); continue
        exp.append(", ".join(s for s, p in zip(src, p_src) if rng.random() < p))
    df["exposure_raw"] = exp
    df["open_knowledge"] = rng.choice(OPEN_TEXT, size=n)
    # Model a little behaviour signal from waste access so domain models have something to show.
    acc_code = df["access_waste"].map(ctx["access"]["coding"])
    for q in ("Q28", "Q30"):
        bump = (acc_code.fillna(1.5) - 1.5) * 0.4
        df[q] = np.where(df[q].isna(), np.nan, np.clip(np.round(df[q] + bump), 0, 5))
    return df
