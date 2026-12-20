"""End-to-end tests of the full pipeline on the SYNTHETIC demonstration dataset.

The locked numbers in tests/expected_synthetic.json come from synthetic data only.
They check that the computation is reproducible; they are not findings."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bsdsf.io import load_config, load_responses, validate_responses, prepare_form_export, schema_template
from bsdsf.pipeline import run
from bsdsf.report import load_record, render_markdown
from bsdsf.review_packet import build_packet
from bsdsf.synthetic import generate

DEMO = ROOT / "examples" / "synthetic_demo_responses.csv"
EXPECTED = json.load(open(ROOT / "tests" / "expected_synthetic.json"))
CFG = load_config()


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    s = run(DEMO, out, group_col="site", run_r=False, make_figures=True)
    return out, s


def test_demo_file_is_labelled_synthetic():
    d = pd.read_csv(DEMO)
    assert (d["data_origin"].str.startswith("SYNTHETIC")).all()
    assert d.respondent_id.str.startswith("SYN").all()


def test_demo_validates():
    assert validate_responses(load_responses(DEMO, CFG), CFG)["ok"]


def test_locked_results_reproduced(result):
    out, s = result
    d = pd.read_csv(out / "empirical" / "E03_construct_descriptives.csv").query("group == 'All'").set_index("construct")
    for k, v in EXPECTED["construct_means"].items():
        assert d.loc[k, "mean"] == pytest.approx(v, abs=1e-9)
    rel = pd.read_csv(out / "empirical" / "E02_reliability.csv").set_index("construct").alpha
    for k, v in EXPECTED["alpha"].items():
        assert rel[k] == pytest.approx(v, abs=1e-9)
    m = pd.read_csv(out / "framework" / "mode_comparison.csv").set_index("mode").pct_empty_shortlist
    for k, v in EXPECTED["pct_empty_by_mode"].items():
        assert m[k] == pytest.approx(v, abs=1e-9)
    S = pd.read_csv(out / "framework" / "respondent_mode_summary.csv").fillna("")
    assert hashlib.sha256("|".join(S.C_context_enriched_shortlist).encode()).hexdigest() == EXPECTED["modeC_shortlists_sha256"]


def test_outputs_written(result):
    out, _ = result
    for f in ["00_run_manifest.json", "00_validation_report.json", "summary.json", "empirical/E05_construct_contrasts.csv",
              "empirical/E06_group_comparison.csv", "empirical/E07_context_prevalence.csv", "empirical/E08_domain_models.csv",
              "empirical/cfa/cfa_ml_fit.csv", "framework/calibration.json", "framework/individual_records.jsonl",
              "framework/sensitivity.csv", "qualitative/human_coding_sheet.csv", "figures/fig3_bdm_patterns.png"]:
        assert (out / f).exists(), f
    man = json.load(open(out / "00_run_manifest.json"))
    assert man["input_sha256"] == hashlib.sha256(DEMO.read_bytes()).hexdigest() and man["seed"] == 20261220


def test_rerun_is_deterministic(result, tmp_path):
    out, _ = result
    run(DEMO, tmp_path, group_col="site", run_r=False, sensitivity=False, make_figures=False)
    for f in ["empirical/E05_construct_contrasts.csv", "framework/respondent_mode_summary.csv", "framework/individual_records.jsonl"]:
        assert (out / f).read_bytes() == (tmp_path / f).read_bytes(), f


def test_frozen_calibration_applies_to_new_respondents(result, tmp_path):
    out, _ = result
    new = pd.read_csv(DEMO).head(12)
    new.to_csv(tmp_path / "new.csv", index=False)
    run(tmp_path / "new.csv", tmp_path / "o", calibration=out / "framework" / "calibration.json",
        run_r=False, sensitivity=False, make_figures=False)
    a = pd.read_csv(out / "framework" / "respondent_mode_summary.csv").head(12).fillna("")
    b = pd.read_csv(tmp_path / "o" / "framework" / "respondent_mode_summary.csv").fillna("")
    assert list(a.C_context_enriched_shortlist) == list(b.C_context_enriched_shortlist)


def test_numeric_context_codes_give_same_result(result, tmp_path):
    out, _ = result
    d = pd.read_csv(DEMO)
    for kind in ("access", "control", "barriers"):
        cod = CFG["context"][kind]["coding"]
        for dom in CFG["context"][kind]["domains"]:
            d[f"{kind}_{dom}"] = d[f"{kind}_{dom}"].map(lambda v: v if pd.isna(v) else ("" if cod[v] is None else cod[v]))
    d.to_csv(tmp_path / "num.csv", index=False)
    run(tmp_path / "num.csv", tmp_path / "o", calibration=out / "framework" / "calibration.json",
        run_r=False, sensitivity=False, make_figures=False)
    a = pd.read_csv(out / "framework" / "respondent_mode_summary.csv").fillna("")
    b = pd.read_csv(tmp_path / "o" / "framework" / "respondent_mode_summary.csv").fillna("")
    assert list(a.C_context_enriched_shortlist) == list(b.C_context_enriched_shortlist)


def test_invalid_input_is_rejected(tmp_path):
    d = pd.read_csv(DEMO).head(40)
    d.loc[0, "Q9"] = 9
    d.loc[1, "access_waste"] = "Sometimes"
    d.to_csv(tmp_path / "bad.csv", index=False)
    rep = validate_responses(load_responses(tmp_path / "bad.csv", CFG), CFG)
    assert not rep["ok"] and any("Q9" in e for e in rep["errors"]) and any("access_waste" in e for e in rep["errors"])
    with pytest.raises(ValueError):
        run(tmp_path / "bad.csv", tmp_path / "o", run_r=False)


def test_missing_context_columns_are_insufficient_information(tmp_path):
    d = pd.read_csv(DEMO).head(60).drop(columns=[c for c in pd.read_csv(DEMO).columns if c.startswith("access_")])
    d.to_csv(tmp_path / "noacc.csv", index=False)
    run(tmp_path / "noacc.csv", tmp_path / "o", run_r=False, sensitivity=False, make_figures=False)
    rec = load_record(tmp_path / "o" / "framework" / "individual_records.jsonl", "SYN0001")
    assert any(s.startswith("ACCESS_CONSTRAINT:") for s in rec["modes"]["C_context_enriched"]["bdm"]["insufficient_information"])


def test_form_export_adapter_drops_identifiers():
    raw = pd.DataFrame({"Timestamp": ["2026-01-01"], "Email address": ["someone@example.org"],
                        "Q3. Institution": ["Example College"], "Q4. Programme": ["X"],
                        "Q9. Item": [3], "Q41. Access [Waste recycling]": ["Accessible"],
                        "Q44. Exposure": ["Workshops or seminars"], "Q8. Meaning": ["text"]})
    t = prepare_form_export(raw, CFG)
    assert "Email address" not in t and "Timestamp" not in t and "programme" not in t
    assert set(t.columns) == {"respondent_id", "institution", "Q9", "access_waste", "exposure_raw", "open_knowledge"}
    assert not t.astype(str).apply(lambda c: c.str.contains("@")).any().any()


def test_template_has_all_required_columns():
    cols = set(schema_template(CFG).columns)
    assert {"Q9", "Q40", "access_waste", "barriers_support", "exposure_raw"} <= cols


def test_individual_report_renders(result):
    out, _ = result
    md = render_markdown(load_record(out / "framework" / "individual_records.jsonl", "SYN0002"))
    assert "Decision support for human review" in md and "## Candidate interventions" in md


def test_review_packet_blinds_modes(result, tmp_path):
    out, _ = result
    key = build_packet(out / "framework", tmp_path)
    sheet = pd.read_csv(tmp_path / "rating_sheet.csv")
    assert "mode" not in sheet.columns and len(key) == 3 * sheet.case.nunique()
    assert (tmp_path / "ANALYST_ONLY_mode_key.csv").exists()


def test_generator_is_deterministic():
    a, b = generate(50, seed=1), generate(50, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert validate_responses(a, CFG)["ok"]
