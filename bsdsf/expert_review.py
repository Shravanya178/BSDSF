"""Formative expert evaluation of BSDSF decision-support outputs.

Evaluates shortlists as judged by experts. It is NOT evidence that any intervention changes behaviour.

Inputs
  --ratings  completed rating_sheet.csv per reviewer (file name = reviewer id); one row per case x shortlist
  --key      ANALYST_ONLY_mode_key.csv (case, label X/Y/Z -> mode)

Pre-specified analysis
  * Primary outcome: holistic_relevance_1to5, one rating per non-empty shortlist (shortlist size
    therefore does not affect the score). Averaged over reviewers per case and mode.
  * Primary analysis: complete triplets only (cases where all three modes returned a shortlist).
    Friedman test, Kendall's W; pairwise Wilcoxon signed-rank, Holm; matched-pairs rank-biserial.
  * Empty shortlists are never scored as lowest relevance. They are rated separately
    (no_candidate_appropriate_1to5) and reported descriptively per mode.
  * Sensitivity: decision-appropriateness score on all cases = holistic relevance for a non-empty
    shortlist, no-candidate appropriateness for an empty one; same tests.
  * Prerequisite violations (non-empty shortlists): rate per mode; Cochran's Q on complete triplets;
    pairwise exact McNemar, Holm.
  * Agreement: quadratic-weighted Cohen's kappa per reviewer pair on the primary outcome;
    ICC(2,1) and ICC(2,k) as supplementary (two-way random, absolute agreement,
    case-mode shortlists as targets, reviewers as raters).
"""
from __future__ import annotations
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar

OUTCOMES = ["holistic_relevance_1to5", "feasibility_1to5", "evidence_suitability_1to5", "agree_with_explanation_1to5"]
EMPTY_OUTCOME = "no_candidate_appropriate_1to5"
MODES = ["A_score_only", "B_context_filtered", "C_context_enriched"]


def load(ratings: list[Path], key: Path) -> pd.DataFrame:
    k = pd.read_csv(key)[["case", "label", "mode"]]
    frames = []
    for p in ratings:
        r = pd.read_csv(p, dtype=str); r["reviewer"] = p.stem; frames.append(r)
    r = pd.concat(frames, ignore_index=True)
    r["case"] = r["case"].astype(int)
    r = r.merge(k, left_on=["case", "shortlist"], right_on=["case", "label"], how="left")
    if r["mode"].isna().any():
        raise ValueError("Some rating rows could not be matched to the key")
    r["empty_shortlist"] = r["empty_shortlist"].astype(int)
    r["target"] = r["case"].astype(str) + "|" + r["mode"]
    for o in OUTCOMES + [EMPTY_OUTCOME]:
        r[o] = pd.to_numeric(r[o].replace("n/a", np.nan), errors="coerce")
        bad = r[o].notna() & ~r[o].between(1, 5)
        if bad.any():
            raise ValueError(f"{o}: values outside 1 to 5")
    if (r.loc[r.empty_shortlist == 1, OUTCOMES[0]].notna()).any():
        raise ValueError("An empty shortlist must not receive a relevance rating")
    r["violation"] = r["any_prerequisite_violated_yes_no"].astype(str).str.strip().str.lower().map(
        {"yes": 1, "y": 1, "no": 0, "n": 0})
    r["decision_appropriateness"] = r[OUTCOMES[0]].where(r.empty_shortlist == 0, r[EMPTY_OUTCOME])
    return r


def rank_biserial(x, y):
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    rk = rankdata(np.abs(d))
    wp, wm = rk[d > 0].sum(), rk[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def icc2(mat: np.ndarray) -> tuple[float, float]:
    """ICC(2,1) and ICC(2,k), Shrout and Fleiss (1979), on complete rows only."""
    mat = mat[~np.isnan(mat).any(axis=1)]
    n, k = mat.shape
    gm = mat.mean()
    msr = k * ((mat.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((mat.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((mat - mat.mean(1, keepdims=True) - mat.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    icc21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc2k = (msr - mse) / (msr + (msc - mse) / n)
    return float(icc21), float(icc2k)


def compare(r: pd.DataFrame, outcome: str) -> dict:
    cm = r.groupby(["case", "mode"])[outcome].mean().unstack("mode").reindex(columns=MODES).dropna()
    res = {"outcome": outcome, "n_cases": int(len(cm)),
           "median_by_mode": cm.median().round(3).to_dict(), "mean_by_mode": cm.mean().round(3).to_dict()}
    stat, p = friedmanchisquare(*[cm[m] for m in MODES])
    res["friedman_chi2"], res["friedman_p"] = float(stat), float(p)
    res["kendalls_W"] = float(stat / (len(cm) * (len(MODES) - 1)))
    pairs = list(itertools.combinations(MODES, 2))
    rows = []
    for a, b in pairs:
        w = wilcoxon(cm[a], cm[b], zero_method="wilcox")
        rows.append({"pair": f"{a} vs {b}", "W": float(w.statistic), "p": float(w.pvalue),
                     "rank_biserial": rank_biserial(cm[a], cm[b]),
                     "median_difference": float((cm[a] - cm[b]).median())})
    adj = multipletests([x["p"] for x in rows], method="holm")[1]
    for x, q in zip(rows, adj):
        x["p_holm"] = float(q)
    res["pairwise"] = rows
    return res


def violations(r: pd.DataFrame) -> dict:
    v = r.groupby(["case", "mode"])["violation"].max().unstack("mode").reindex(columns=MODES).dropna().astype(int)
    out = {"n_cases": int(len(v)), "rate_by_mode": v.mean().round(3).to_dict()}
    q = cochrans_q(v.to_numpy())
    out["cochrans_q"], out["cochrans_p"] = float(q.statistic), float(q.pvalue)
    rows = []
    for a, b in itertools.combinations(MODES, 2):
        t = pd.crosstab(v[a], v[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        m = mcnemar(t.to_numpy(), exact=True)
        rows.append({"pair": f"{a} vs {b}", "p": float(m.pvalue)})
    adj = multipletests([x["p"] for x in rows], method="holm")[1]
    for x, qq in zip(rows, adj):
        x["p_holm"] = float(qq)
    out["pairwise_mcnemar"] = rows
    return out


def agreement(r: pd.DataFrame, outcome: str) -> dict:
    wide = r.pivot_table(index="target", columns="reviewer", values=outcome, aggfunc="first")
    revs = list(wide.columns)
    kap = []
    for a, b in itertools.combinations(revs, 2):
        x = wide[[a, b]].dropna()
        kap.append({"pair": f"{a} vs {b}", "n_shortlists": int(len(x)),
                    "weighted_kappa_quadratic": float(cohen_kappa_score(x[a], x[b], weights="quadratic",
                                                                        labels=[1, 2, 3, 4, 5]))})
    out = {"outcome": outcome, "reviewers": revs, "pairwise_kappa": kap}
    if len(revs) >= 2:
        out["ICC2_1"], out["ICC2_k"] = icc2(wide.to_numpy(dtype=float))
        out["ICC_model"] = "two-way random effects, absolute agreement, case-mode shortlists as targets, reviewers as raters"
    return out


def run(ratings, key, out, primary=OUTCOMES[0]):
    r = load(ratings, key)
    empty = r[r.empty_shortlist == 1].groupby("mode")[EMPTY_OUTCOME].agg(["count", "mean", "median"])
    res = {"note": "Formative expert evaluation of decision-support outputs; not evidence of behaviour change.",
           "primary_outcome": primary,
           "primary_complete_triplets": compare(r, primary),
           "secondary": [compare(r, o) for o in OUTCOMES if o != primary],
           "empty_shortlists_no_candidate_appropriateness": empty.round(3).reset_index().to_dict("records"),
           "sensitivity_decision_appropriateness_all_cases": compare(r, "decision_appropriateness"),
           "prerequisite_violations": violations(r[r.empty_shortlist == 0]),
           "agreement_primary": agreement(r[r.empty_shortlist == 0], primary)}
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "expert_review_results.json", "w"), indent=2, default=float)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", nargs="+", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", default="outputs/expert_review")
    a = ap.parse_args()
    run([Path(p) for p in a.ratings], Path(a.key), Path(a.out))
    print("done")
