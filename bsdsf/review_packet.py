"""Build a blinded expert-review packet from framework outputs.

Case selection (pre-specified, fixed seed):
  n_per_stratum cases where all three modes return a shortlist and the top option differs between A and C,
  n_per_stratum cases where A (and B) return nothing but C returns a shortlist,
  the rest drawn at random, up to n_cases.
Shortlists are labelled X/Y/Z in a random order per case; the mode key is written to a separate
file that must be withheld from reviewers. Rating is at SHORTLIST level (one holistic relevance
rating per shortlist, primary outcome); an empty shortlist gets a separate rating of whether
returning no candidate was appropriate. Protocol: docs/EXPERT_REVIEW_PROTOCOL.md.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20261220
MODES = ["A_score_only", "B_context_filtered", "C_context_enriched"]


def build_packet(fw, out, n_cases: int = 30, n_per_stratum: int = 10, seed: int = SEED) -> pd.DataFrame:
    fw, out = Path(fw), Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    S = pd.read_csv(fw / "respondent_mode_summary.csv", dtype={"respondent_id": str}).fillna("")
    recs = {}
    with open(fw / "individual_records.jsonl") as fh:
        for line in fh:
            r = json.loads(line); recs[str(r["respondent_id"])] = r
    allne = S[(S.A_score_only_empty == 0) & (S.C_context_enriched_empty == 0) & (S.B_context_filtered_empty == 0)]
    s1 = allne[allne.A_score_only_top1 != allne.C_context_enriched_top1]
    s2 = S[(S.A_score_only_empty == 1) & (S.C_context_enriched_empty == 0)]
    pick1 = list(rng.choice(s1.respondent_id, min(n_per_stratum, len(s1)), replace=False)) if len(s1) else []
    s2 = s2[~s2.respondent_id.isin(pick1)]
    pick2 = list(rng.choice(s2.respondent_id, min(n_per_stratum, len(s2)), replace=False)) if len(s2) else []
    rest = S[~S.respondent_id.isin(pick1 + pick2)]
    k3 = max(0, min(n_cases - len(pick1) - len(pick2), len(rest)))
    pick3 = list(rng.choice(rest.respondent_id, k3, replace=False)) if k3 else []
    picks = [(p, "modes differ") for p in pick1] + [(p, "only C returns options") for p in pick2] + [(p, "random") for p in pick3]
    picks = [picks[i] for i in rng.permutation(len(picks))]
    cases, sheet, key = [], [], []
    for ci, (rid, stratum) in enumerate(picks, 1):
        rec = recs[str(rid)]; bC = rec["modes"]["C_context_enriched"]["bdm"]
        profile = {"constructs_raw_mean": {k: (None if v.get("raw_mean") is None else round(v["raw_mean"], 2))
                                            for k, v in bC["constructs"].items()},
                   "context": {k: v for k, v in bC.get("context", {}).items() if not k.startswith("exposure_none")}}
        labels = rng.permutation(["X", "Y", "Z"])
        sl = {}
        for lab, m in zip(labels, MODES):
            r = rec["modes"][m]["result"]
            sl[lab] = [{"rank": i + 1, "option": x["name"], "explanation": x["explanation"]} for i, x in enumerate(r["shortlist"])] \
                or [{"rank": None, "option": "No suitable candidate returned", "explanation": [r.get("message", "")]}]
            key.append({"case": ci, "label": lab, "mode": m, "respondent_id": rid, "stratum": stratum})
            empty = not r["shortlist"]
            na = "n/a"
            sheet.append({"case": ci, "shortlist": lab, "options": " | ".join(o["option"] for o in sl[lab]), "empty_shortlist": int(empty),
                          "holistic_relevance_1to5": na if empty else "", "no_candidate_appropriate_1to5": "" if empty else na,
                          "feasibility_1to5": na if empty else "", "evidence_suitability_1to5": na if empty else "",
                          "agree_with_explanation_1to5": "", "any_prerequisite_violated_yes_no": na if empty else "", "comments": ""})
        cases.append({"case": ci, "profile": profile, "shortlists": {k: sl[k] for k in sorted(sl)}})
    json.dump(cases, open(out / "review_cases.json", "w"), indent=1, default=float)
    pd.DataFrame(sheet).sort_values(["case", "shortlist"]).to_csv(out / "rating_sheet.csv", index=False)
    pd.DataFrame(key).to_csv(out / "ANALYST_ONLY_mode_key.csv", index=False)
    (out / "README.txt").write_text(
        "Send reviewers review_cases.json and a copy of rating_sheet.csv each.\n"
        "Do NOT send ANALYST_ONLY_mode_key.csv: it reveals which mode produced each shortlist.\n"
        "Analyse completed sheets with: python -m bsdsf review-analyse --ratings r1.csv r2.csv --key ANALYST_ONLY_mode_key.csv --out <dir>\n")
    return pd.DataFrame(key)
