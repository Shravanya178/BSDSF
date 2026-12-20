"""Human-readable report for one respondent, built from an individual record."""
from __future__ import annotations
import json
from pathlib import Path

from .bdm import PATTERN_LABELS

NAMES = {"K": "Knowledge (self-perceived)", "A": "Attitude", "W": "Willingness to act", "B": "Self-reported behaviour",
         "SE": "Self-efficacy"}


def load_record(records_jsonl, respondent_id: str) -> dict:
    with open(records_jsonl) as fh:
        for line in fh:
            r = json.loads(line)
            if str(r["respondent_id"]) == str(respondent_id):
                return r
    raise KeyError(f"respondent {respondent_id} not found in {records_jsonl}")


def render_markdown(rec: dict, mode: str = "C_context_enriched") -> str:
    b, r = rec["modes"][mode]["bdm"], rec["modes"][mode]["result"]
    L = [f"# BSDSF decision-support record: {rec['respondent_id']}", "",
         f"Mode: `{mode}` | calibration: `{rec.get('calibration_version')}`", "",
         "> Decision support for human review. Patterns are indicative hypotheses from self-reported data; "
         "no option listed here has been shown to work for this person or population.", "",
         "## Construct profile (BSSV)", "", "| Construct | Mean | 95% band (SEM) | z vs reference |", "|---|---|---|---|"]
    for k, v in b["constructs"].items():
        if v.get("raw_mean") is None:
            L.append(f"| {NAMES.get(k, k)} | missing | | |")
        else:
            lo, hi = v["band95"]
            L.append(f"| {NAMES.get(k, k)} | {v['raw_mean']:.2f} | {lo:.2f} to {hi:.2f} | {v['z_reference']:+.2f} |")
    L += ["", "## Patterns (Behavioural Diagnosis Matrix)", ""]
    if b["patterns"]:
        for p in b["patterns"]:
            L.append(f"- **{p['code']}**: {PATTERN_LABELS.get(p['code'], p['label'])}"
                     + (f" (domains: {', '.join(p['domains'])})" if p.get("domains") else ""))
    else:
        L.append("- No pattern detected.")
    if b["insufficient_information"]:
        L.append(f"- Insufficient information for: {', '.join(b['insufficient_information'])}")
    L += ["", "## Candidate interventions", ""]
    if not r["shortlist"]:
        L.append(r.get("message", "No candidate returned."))
    for i, x in enumerate(r["shortlist"], 1):
        L.append(f"### {i}. {x['name']} (`{x['id']}`)")
        L += [f"- {e}" for e in x["explanation"]]
        L.append("")
    if r["also_retained"]:
        L += ["Also retained (lower order): " + ", ".join(f"{x['name']} (`{x['id']}`)" for x in r["also_retained"]), ""]
    L += ["## Limitations", ""] + [f"- {s}" for s in b["limitations"]]
    return "\n".join(L) + "\n"


def write_report(records_jsonl, respondent_id, out_path, mode="C_context_enriched") -> Path:
    out_path = Path(out_path)
    out_path.write_text(render_markdown(load_record(records_jsonl, respondent_id), mode), encoding="utf-8")
    return out_path
