"""Decision Support Layer: R_s = f(BDM_s, C_s, IKB).

Transparent rule-based prerequisite filtering and ordering, no learned weights.
Each kept and rejected option carries its reasons. Output is for human review.

Three modes for controlled comparison (see analysis script):
  A score_only        construct patterns only, no context prerequisite check
  B context_filtered  construct patterns only, context prerequisites checked
  C context_enriched  construct and context patterns, context prerequisites checked

Ordering (lexicographic, documented rather than weighted):
  1. not deprioritised by the student's context
  2. evidence status (none < identified < reviewed < contextually_applicable)
  3. number of matched patterns plus matched barriers
  4. id (stable tie-break)
This is a rule-based baseline; an MCDA ranking layer can be compared against it later.
"""
from __future__ import annotations
import numpy as np

from .bdm import DOMAINS, CONSTRUCT_PATTERNS, link_type
from .ikb import evidence_rank, EVIDENCE_STATUS, evidence_class_rank

MODES = {
    "A_score_only": {"use_context": False, "context_triggers": False, "screen": False},
    "B_context_filtered": {"use_context": True, "context_triggers": False, "screen": True},
    "C_context_enriched": {"use_context": True, "context_triggers": True, "screen": True},
}


def _domains_of(rec):
    return list(DOMAINS) if "any" in rec["domains"] else rec["domains"]


def check_requirements(rec, ctx):
    """Return (ok, satisfied_domains, reasons)."""
    doms = _domains_of(rec)
    ok_domains = set(doms)
    reasons = []
    for req in rec["requires"]:
        fld = req["field"]
        sat, unknown = set(), []
        for d in doms:
            v = ctx.get(DOMAINS[d][fld], np.nan)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                unknown.append(d)
                continue
            if ("min" in req and v < req["min"]) or ("max" in req and v > req["max"]):
                continue
            sat.add(d)
        if not sat:
            rule = f"{fld} >= {req['min']}" if "min" in req else f"{fld} <= {req['max']}"
            msg = f"requirement '{rule}' not met in any of its domains {doms}"
            if unknown:
                msg += f" (no information for {unknown})"
            reasons.append(msg)
        ok_domains &= sat
    return (not reasons and bool(ok_domains)), sorted(ok_domains), reasons


def match(bdm: dict, ikb: list[dict], *, screen: bool = True, top_n: int = 3,
          min_evidence: str = "none", order_by: str = "spec") -> dict:
    """order_by='spec' follows v0.2 ordering exactly. order_by='evidence_class' is a labelled
    extension (EXT-2) that replaces evidence status with the IKB 1.0 evidence class in step 2;
    it is used only for sensitivity analysis."""
    codes = set(bdm["pattern_codes"])
    ctx = bdm.get("context", {})
    strong_barriers = set()
    for p in bdm["patterns"]:
        if p["code"] == "STRONG_BARRIER":
            strong_barriers = set(p["evidence"])
    kept, rejected = [], []
    for rec in ikb:
        hit = set(codes & set(rec["targets_patterns"]))
        bar_hit = sorted(strong_barriers & set(rec.get("targets_barriers", [])))
        if "STRONG_BARRIER" in hit and not bar_hit:
            hit.discard("STRONG_BARRIER")
        if "ACCESS_CONSTRAINT" in hit:
            acc_dom = next((p["domains"] for p in bdm["patterns"] if p["code"] == "ACCESS_CONSTRAINT"), [])
            if not set(acc_dom) & set(_domains_of(rec)):
                hit.discard("ACCESS_CONSTRAINT")
        hit = sorted(hit)
        if not hit:
            rejected.append({"id": rec["id"], "name": rec["name"], "reasons": ["addresses none of the detected patterns"]})
            continue
        domains = _domains_of(rec)
        if screen:
            ok, domains, reasons = check_requirements(rec, ctx)
            if not ok:
                rejected.append({"id": rec["id"], "name": rec["name"], "reasons": reasons})
                continue
        if evidence_rank(rec["evidence_status"]) < evidence_rank(min_evidence):
            rejected.append({"id": rec["id"], "name": rec["name"],
                             "reasons": [f"evidence status '{rec['evidence_status']}' below required '{min_evidence}'"]})
            continue
        depri = sorted(codes & set(rec["deprioritise_if"])) if screen else []
        why = [f"addresses detected pattern(s): {', '.join(hit)}"]
        if bar_hit:
            why.append(f"targets reported strong barrier(s): {', '.join(bar_hit)}")
        if rec["requires"] and screen:
            why.append(f"context requirements met in domain(s): {', '.join(domains)}")
        links = sorted({link_type(d) for d in domains})
        if domains and "any" not in rec["domains"]:
            why.append("domain link: " + ", ".join(
                f"{d} ({'behaviour measured in survey' if link_type(d) == 'behaviour_linked' else 'opportunity constraint only, behaviour not measured'})"
                for d in domains))
        if depri:
            why.append(f"ranked lower because {', '.join(depri)} suggests this is not the main constraint")
        why.append(f"mechanism: {rec['function']} ({', '.join(rec['com_b'])})")
        why.append(f"evidence status: {rec['evidence_status']}"
                   + ("" if evidence_rank(rec["evidence_status"]) >= 2 else ", not yet reviewed in full text; do not present as evidence-based"))
        if "evidence_class" in rec:
            why.append(f"evidence class (IKB 1.0): {rec['evidence_class']}; expected effect: {rec['effect_summary']}")
            why.append("context match of evidence: " + "; ".join(f"{k}: {v}" for k, v in rec["context_match"].items()))
        if rec.get("requires") and screen:
            why.append("implementation requirement: " + "; ".join(
                f"{q['field']} {'>= ' + str(q['min']) if 'min' in q else '<= ' + str(q['max'])}" for q in rec["requires"]))
        if rec.get("risks"):
            why.append("risks to check: " + "; ".join(rec["risks"]))
        why.append("uncertainty: candidate for human review; no effect in this population has been shown")
        ekey = evidence_class_rank(rec["evidence_class"]) if order_by == "evidence_class" and "evidence_class" in rec \
            else evidence_rank(rec["evidence_status"])
        kept.append({"id": rec["id"], "name": rec["name"], "level": rec["level"], "domains": domains,
                     "domain_links": links, "matched_patterns": hit, "matched_barriers": bar_hit,
                     "deprioritised_by": depri, "evidence_status": rec["evidence_status"],
                     "evidence_class": rec.get("evidence_class"),
                     "references": [e["ref_id"] for e in rec["evidence"] if "ref_id" in e],
                     "explanation": why,
                     "_key": (len(depri) == 0, ekey, len(hit) + len(bar_hit))})
    kept.sort(key=lambda r: r["id"])
    kept.sort(key=lambda r: r["_key"], reverse=True)
    for r in kept:
        r.pop("_key")
    out = {"shortlist": kept[:top_n], "also_retained": kept[top_n:], "rejected": rejected,
           "screened_by_context": screen, "bdm_status": bdm.get("status")}
    if not kept:
        if bdm.get("status") == "insufficient_information":
            out["message"] = "Insufficient information to identify patterns. Collect the missing responses."
        else:
            out["message"] = ("No suitable candidate: no option addresses the detected patterns under the "
                              "reported context. Gather further assessment or context information.")
    return out


def constraint_violations(shortlist: list[dict], ikb: list[dict], ctx: dict) -> int:
    """Shortlisted options whose context prerequisites fail (audits an unscreened shortlist)."""
    byid = {r["id"]: r for r in ikb}
    return sum(not check_requirements(byid[s["id"]], ctx)[0] for s in shortlist)
