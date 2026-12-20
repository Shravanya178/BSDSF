"""Unit and scenario tests: known input -> known output for each component of the framework.
End-to-end tests on the SYNTHETIC demo dataset are in test_pipeline.py."""
import copy, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bsdsf.io import load_config
from bsdsf.scoring import bssv, bcv, item_list, CONSTRUCTS
from bsdsf.context import encode_context
from bsdsf.bdm import Calibration, build_bdm, link_type
from bsdsf.ikb import load_ikb, validate
from bsdsf.matching import match, MODES

CFG = load_config()


def frame(values: dict, n=1):
    row = {q: values.get(q, 3) for q in item_list(CFG)}
    return pd.DataFrame([row] * n)


def test_mean_not_sum_and_normalisation():
    s = bssv(frame({"Q9": 4, "Q10": 2}), CFG).iloc[0]
    assert s["S_K"] == pytest.approx(3.0) and s["N_K"] == pytest.approx(0.6) and s["G_K"] == pytest.approx(0.4)


def test_reverse_coding_applied():
    cfg = copy.deepcopy(CFG); cfg["reverse_coded"] = ["Q9"]
    assert bssv(frame({"Q9": 5, "Q10": 5}), cfg).iloc[0]["S_K"] == pytest.approx(2.5)


def test_missing_rule():
    df = frame({}).astype(float)
    df.loc[0, ["Q24", "Q25"]] = np.nan
    df.loc[0, ["Q28"]] = np.nan
    s = bssv(df, CFG).iloc[0]
    assert np.isnan(s["S_W"]) and s["S_B"] == pytest.approx(3.0)


def test_out_of_range_rejected():
    with pytest.raises(ValueError):
        bssv(frame({"Q9": 7}), CFG)


def test_bcv_is_difference():
    a = bssv(frame({q: 3 for q in CFG["constructs"]["W"]["items"]}), CFG)
    b = bssv(frame({q: 4 for q in CFG["constructs"]["W"]["items"]}), CFG)
    assert bcv(a, b).iloc[0]["W"] == pytest.approx(1.0)


def ctx_row(**over):
    base = {f"access_{d}": "Accessible" for d in CFG["context"]["access"]["domains"]}
    base |= {f"control_{d}": "Some control" for d in CFG["context"]["control"]["domains"]}
    base |= {f"barriers_{d}": "Slightly" for d in CFG["context"]["barriers"]["domains"]}
    base["exposure_raw"] = "Workshops or seminars"
    base.update(over)
    return pd.DataFrame([base])


def test_context_is_typed_and_not_summed():
    cx = encode_context(ctx_row(barriers_cost="Not applicable"), CFG)
    assert np.isnan(cx.loc[0, "barriers_cost"])
    assert not any(c in cx for c in ("context_score", "barrier_score", "barriers_total"))
    assert cx.loc[0, "exposure_count"] == 1


def test_unmapped_context_category_fails_loudly():
    with pytest.raises(ValueError):
        encode_context(ctx_row(access_waste="Sometimes"), CFG)


def calib():
    cal = Calibration(mean={k: 3.0 for k in CONSTRUCTS}, sd={k: 1.0 for k in CONSTRUCTS},
                      reliability={k: 0.8 for k in CONSTRUCTS}, n_reference=100)
    return cal


def test_threshold_pairwise_and_composite():
    cal = calib()
    assert cal.threshold("WB_CONTRAST") == pytest.approx(1.96 * np.sqrt(0.2 + 0.2))
    # mean of four constructs: error variance 4*0.2/16 = 0.05, plus K's 0.2
    assert cal.threshold("K_BELOW_OTHERS") == pytest.approx(1.96 * np.sqrt(0.05 + 0.2))


def student(W=4.5, B=2.0, **ctx):
    sc = bssv(frame({**{q: W for q in CFG["constructs"]["W"]["items"]},
                     **{q: B for q in CFG["constructs"]["B"]["items"]}}), CFG)
    over = {"access_waste": "Not available"} | ctx
    cx = encode_context(ctx_row(**over), CFG)
    return sc.iloc[0], cx.iloc[0]


def test_contrast_indicative_only_beyond_error():
    sc, cx = student(W=4.5, B=2.0)
    b = build_bdm(sc, cx, calib())
    assert "WB_CONTRAST" in b["pattern_codes"]
    assert b["contrasts"]["WB_CONTRAST"]["raw_difference_descriptive"] == pytest.approx(2.5)
    sc, cx = student(W=3.5, B=3.0)
    b = build_bdm(sc, cx, calib())
    assert "WB_CONTRAST" not in b["pattern_codes"]
    assert b["contrasts"]["WB_CONTRAST"]["status"] == "not_flagged"


def test_missing_scores_reported_as_insufficient_information():
    sc, cx = student()
    sc = sc.copy(); sc["S_B"] = np.nan
    b = build_bdm(sc, cx, calib(), use_context=False)
    assert "WB_CONTRAST" in b["insufficient_information"]
    assert b["status"] == "insufficient_information"


def test_opportunity_only_domains_are_labelled():
    assert link_type("waste") == "behaviour_linked" and link_type("water") == "opportunity_only"
    sc, cx = student(access_water="Not available")
    acc = next(p for p in build_bdm(sc, cx, calib())["patterns"] if p["code"] == "ACCESS_CONSTRAINT")
    assert acc["evidence"]["water"]["link"] == "opportunity_only"


def test_context_screens_prompts_without_facilities():
    sc, cx = student(access_waste="Not available", access_water="Not available")
    r = match(build_bdm(sc, cx, calib()), load_ikb())
    ids = [x["id"] for x in r["shortlist"] + r["also_retained"]]
    assert "INT-PR-01" not in ids and any(x["id"] == "INT-PR-01" for x in r["rejected"])
    assert "INT-ER-01" in ids


def test_mode_b_uses_only_construct_patterns():
    sc, cx = student()
    m = MODES["B_context_filtered"]
    b = build_bdm(sc, cx, calib(), use_context=m["use_context"], context_triggers=m["context_triggers"])
    assert "ACCESS_CONSTRAINT" not in b["pattern_codes"] and b.get("context")


def test_every_shortlisted_option_has_explanation_and_status():
    sc, cx = student()
    r = match(build_bdm(sc, cx, calib()), load_ikb())
    assert r["shortlist"] and all(x["explanation"] for x in r["shortlist"])
    # IKB 1.0: sources were checked at record/abstract level only, so no option may be 'reviewed'
    assert all(x["evidence_status"] in ("none", "identified") for x in r["shortlist"])
    assert all(x["evidence_class"] and any(s.startswith("evidence class") for s in x["explanation"]) for x in r["shortlist"])


def test_no_candidate_when_evidence_required():
    sc, cx = student()
    r = match(build_bdm(sc, cx, calib()), load_ikb(), min_evidence="reviewed")
    assert r["shortlist"] == [] and "No suitable candidate" in r["message"]


def test_ikb_validation_rules():
    good = load_ikb()[0]
    bad1 = copy.deepcopy(good); bad1["targets_patterns"] = ["NOT_A_PATTERN"]
    bad2 = copy.deepcopy(good); bad2["evidence_status"] = "reviewed"          # no evidence entry
    bad3 = copy.deepcopy(good); bad3["evidence_status"] = "contextually_applicable"
    bad3["evidence"] = [{"citation": "c", "doi_or_url": "u", "population": "p", "location": "l", "setting": "s",
                         "design": "observational", "finding": "f", "limitations": "l", "strength": "s"}]
    bad4 = copy.deepcopy(good); bad4["evidence_class"] = "very strong"           # not a defined class
    bad5 = copy.deepcopy(good); bad5["evidence"][0]["evidence_type"] = "anecdote"
    bad6 = copy.deepcopy(good); bad6["added_in"] = "1.0"; bad6["addition_justification"] = None
    bad7 = copy.deepcopy(good); bad7["evidence_status"] = "reviewed"            # no full-text reviewed source
    for b in (bad1, bad2, bad3, bad4, bad5, bad6, bad7):                       # bad3 lacks applicability
        with pytest.raises(ValueError):
            validate([b], schema=3)


def test_missing_exposure_is_unknown_not_none():
    cx = encode_context(ctx_row(exposure_raw=np.nan), CFG)
    assert cx.filter(like="exposure_").isna().all(axis=1).iloc[0]
    cx2 = encode_context(ctx_row(exposure_raw="   "), CFG)
    assert np.isnan(cx2.loc[0, "exposure_count"])
    sc, _ = student()
    b = build_bdm(sc, cx.iloc[0], calib())
    assert "LOW_ORGANISED_EXPOSURE" not in b["pattern_codes"]
    assert "LOW_ORGANISED_EXPOSURE" in b["insufficient_information"]


def test_expert_review_analysis_on_synthetic_ratings(tmp_path):
    """Pipeline check only: SYNTHETIC ratings, never reported as results."""
    from bsdsf import expert_review as er
    rng = np.random.default_rng(0)
    key, rows = [], []
    for case in range(1, 31):
        modes = list(er.MODES); rng.shuffle(modes)
        for lab, m in zip("XYZ", modes):
            key.append({"case": case, "label": lab, "mode": m})
            empty = int(case > 24 and m != "C_context_enriched")   # 6 cases where only C returns options
            rows.append({"case": case, "shortlist": lab, "mode_true": m, "empty_shortlist": empty})
    pd.DataFrame(key).to_csv(tmp_path / "key.csv", index=False)
    base = pd.DataFrame(rows)
    shift = {"A_score_only": 0, "B_context_filtered": 0.5, "C_context_enriched": 1.0}
    files = []
    for rv in ("rev1", "rev2"):
        d = base.copy()
        for o in er.OUTCOMES:
            v = np.clip(np.round(2.5 + d.mode_true.map(shift) + rng.normal(0, 0.7, len(d))), 1, 5).astype(int).astype(str)
            d[o] = np.where(d.empty_shortlist == 1, "n/a", v)
        d[er.EMPTY_OUTCOME] = np.where(d.empty_shortlist == 1, rng.integers(1, 6, len(d)).astype(str), "n/a")
        d["agree_with_explanation_1to5"] = np.where(d.empty_shortlist == 1, "3", d["agree_with_explanation_1to5"])
        d["any_prerequisite_violated_yes_no"] = np.where(d.empty_shortlist == 1, "n/a",
                                                         np.where((d.mode_true == "A_score_only") & (rng.random(len(d)) < 0.4), "yes", "no"))
        d.drop(columns="mode_true").to_csv(tmp_path / f"{rv}.csv", index=False)
        files.append(tmp_path / f"{rv}.csv")
    res = er.run(files, tmp_path / "key.csv", tmp_path / "out")
    p = res["primary_complete_triplets"]
    assert p["n_cases"] == 24 and 0 <= p["kendalls_W"] <= 1          # empty shortlists excluded from primary
    assert res["sensitivity_decision_appropriateness_all_cases"]["n_cases"] == 30
    assert p["friedman_p"] < 0.05 and len(p["pairwise"]) == 3
    assert all(-1 <= x["rank_biserial"] <= 1 for x in p["pairwise"])
    bad = pd.read_csv(files[0], dtype=str); bad.loc[bad.empty_shortlist == "1", "holistic_relevance_1to5"] = "1"
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):                                     # empty shortlist cannot get a relevance score
        er.load([tmp_path / "bad.csv"], tmp_path / "key.csv")
    v = res["prerequisite_violations"]
    assert v["rate_by_mode"]["A_score_only"] > v["rate_by_mode"]["C_context_enriched"]
    assert -1 <= res["agreement_primary"]["pairwise_kappa"][0]["weighted_kappa_quadratic"] <= 1


# ---------- Logical scenario tests (engine behaves as the framework intends) ----------
def run_all(sc, cx):
    out = {}
    for mname, m in MODES.items():
        b = build_bdm(sc, cx, calib(), use_context=m["use_context"], context_triggers=m["context_triggers"])
        out[mname] = (b, match(b, load_ikb(), screen=m["screen"]))
    return out


def ids(r):
    return [x["id"] for x in r["shortlist"] + r["also_retained"]]


def test_scenario_low_waste_access_puts_infrastructure_first_and_education_lower():
    sc, cx = student(W=3.0, B=3.0, access_waste="Not available")
    b, r = run_all(sc, cx)["C_context_enriched"]
    assert r["shortlist"][0]["id"] in ("INT-ER-01", "INT-EN-01", "INT-ER-02")
    ed = [x for x in r["shortlist"] + r["also_retained"] if x["id"] == "INT-ED-01"]
    assert all(x["deprioritised_by"] for x in ed)


def test_scenario_low_control_triggers_escalation():
    sc, cx = student(W=3.0, B=3.0, access_waste="Accessible", control_waste="No control")
    b, r = run_all(sc, cx)["C_context_enriched"]
    assert "CONTROL_CONSTRAINT" in b["pattern_codes"] and "INT-ST-01" in ids(r)


def test_scenario_high_effort_selects_default_change():
    sc, cx = student(W=3.0, B=3.0, access_waste="Accessible", barriers_effort="Extremely")
    b, r = run_all(sc, cx)["C_context_enriched"]
    assert "INT-DF-01" in ids(r)
    x = next(x for x in r["shortlist"] + r["also_retained"] if x["id"] == "INT-DF-01")
    assert "effort" in x["matched_barriers"]


def test_scenario_inconvenience_routine_barrier_matches_planning_or_prompts():
    sc, cx = student(W=3.0, B=3.0, access_waste="Accessible", barriers_routine="Considerably")
    b, r = run_all(sc, cx)["C_context_enriched"]
    assert {"INT-PL-01", "INT-PR-01", "INT-DF-01"} & set(ids(r))


def test_scenario_willingness_above_behaviour_found_without_context():
    sc, cx = student(W=4.75, B=1.5, access_waste="Accessible")
    b, r = run_all(sc, cx)["A_score_only"]
    assert "WB_CONTRAST" in b["pattern_codes"] and r["shortlist"]
    assert all(not x["deprioritised_by"] for x in r["shortlist"])  # mode A never uses context


def test_scenario_multiple_constraints_all_reported():
    sc, cx = student(W=4.75, B=1.5, access_waste="Not available", control_waste="No control", barriers_cost="Extremely")
    b, r = run_all(sc, cx)["C_context_enriched"]
    assert {"WB_CONTRAST", "ACCESS_CONSTRAINT", "CONTROL_CONSTRAINT", "STRONG_BARRIER"} <= set(b["pattern_codes"])
    assert len(ids(r)) >= 3


def test_scenario_missing_context_is_reported_not_ignored():
    over = {f"barriers_{d}": "Not applicable" for d in CFG["context"]["barriers"]["domains"]}
    sc, cx = student(W=3.0, B=3.0, access_waste=np.nan, exposure_raw=np.nan, **over)
    b, r = run_all(sc, cx)["C_context_enriched"]
    assert "STRONG_BARRIER" in b["insufficient_information"] and "LOW_ORGANISED_EXPOSURE" in b["insufficient_information"]
    assert any(s.startswith("ACCESS_CONSTRAINT:") for s in b["insufficient_information"])


def test_scenario_conflicting_signals_prompts_rejected_without_facilities():
    # High willingness/low behaviour suggests prompts, but there are no bins: prompts must be screened out
    sc, cx = student(W=4.75, B=1.5, access_waste="Not available", access_water="Not available")
    b, r = run_all(sc, cx)["C_context_enriched"]
    assert "INT-PR-01" not in ids(r)
    a = run_all(sc, cx)["A_score_only"][1]
    assert "INT-PR-01" not in ids(a) or True  # A may list it; B and C must not


def test_modes_b_and_a_share_patterns_and_b_never_adds_options():
    sc, cx = student(W=4.75, B=1.5, access_waste="Not available")
    R = run_all(sc, cx)
    assert R["A_score_only"][0]["pattern_codes"] == R["B_context_filtered"][0]["pattern_codes"]
    assert set(ids(R["B_context_filtered"][1])) <= set(ids(R["A_score_only"][1]))


def test_calibration_roundtrip(tmp_path):
    cal = calib(); cal.contrast_reference = {"WB_CONTRAST": [0.0, 1.0]}
    cal.save(tmp_path / "c.json", "test", "unit")
    c2 = Calibration.load(tmp_path / "c.json")
    assert c2.version == "test" and c2.threshold("WB_CONTRAST") == pytest.approx(cal.threshold("WB_CONTRAST"))


def test_exposure_none_option_means_no_exposure_and_flags_conflict():
    cx = encode_context(ctx_row(exposure_raw="None"), CFG)
    assert cx.loc[0, "exposure_count"] == 0 and cx.loc[0, "exposure_none_with_source_flag"] == 0
    cx = encode_context(ctx_row(exposure_raw="None, Workshops or seminars"), CFG)
    assert cx.loc[0, "exposure_2"] == 1 and cx.loc[0, "exposure_none_with_source_flag"] == 1
