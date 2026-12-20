"""Load and validate the Intervention Knowledge Base (schema version 2)."""
from __future__ import annotations
from pathlib import Path
import yaml

from .bdm import PATTERN_LABELS, DOMAINS
from .scoring import CONSTRUCTS

REQUIRED = ["id", "name", "category", "function", "com_b", "target_constructs", "targets_patterns",
            "domains", "requires", "deprioritise_if", "level", "feasibility", "evaluation_measures",
            "evidence", "evidence_status", "applicability"]
EVIDENCE_STATUS = ["none", "identified", "reviewed", "contextually_applicable"]  # ordered
EVIDENCE_FIELDS = ["citation", "doi_or_url", "population", "location", "setting", "design",
                   "finding", "limitations", "strength"]
DESIGNS = {"experimental", "quasi_experimental", "observational", "qualitative", "review"}
# Evidence classes (IKB 1.0). Defined before they were applied; see ikb/EVIDENCE_CLASSES.md.
EVIDENCE_CLASSES = ["unverified", "theoretical", "indirect", "preliminary", "moderate", "strong"]  # ordered
EVIDENCE_TYPES = {"effectiveness", "theoretical", "indirect", "risk"}
REQUIRED_V3 = ["description", "target_behaviour", "theoretical_foundation", "evidence_class",
               "evidence_class_rationale", "context_match", "risks", "effect_summary", "added_in"]


def evidence_class_rank(c: str) -> int:
    return EVIDENCE_CLASSES.index(c)
ROOT = Path(__file__).resolve().parents[1]


def evidence_rank(status: str) -> int:
    return EVIDENCE_STATUS.index(status)


def load_ikb(path: str | Path | None = None) -> list[dict]:
    path = Path(path) if path else ROOT / "ikb" / "interventions.yaml"
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    recs = data["interventions"]
    validate(recs, schema=data.get("schema_version", 2))
    return recs


def validate(recs: list[dict], schema: int = 2) -> None:
    ids = set()
    for r in recs:
        if schema >= 3:
            miss3 = [f for f in REQUIRED_V3 if f not in r]
            if miss3:
                raise ValueError(f"{r.get('id')}: missing IKB 1.0 fields {miss3}")
            if r["evidence_class"] not in EVIDENCE_CLASSES:
                raise ValueError(f"{r['id']}: evidence_class must be one of {EVIDENCE_CLASSES}")
            for e in r["evidence"]:
                if e.get("evidence_type") not in EVIDENCE_TYPES:
                    raise ValueError(f"{r['id']}: evidence_type must be one of {sorted(EVIDENCE_TYPES)}")
                if not e.get("verified_from"):
                    raise ValueError(f"{r['id']}: every evidence entry needs verified_from")
            if r["evidence_status"] in ("reviewed", "contextually_applicable") and not any(
                    e.get("verified_level") == "full_text_reviewed" for e in r["evidence"]):
                raise ValueError(f"{r['id']}: status {r['evidence_status']} needs at least one full-text reviewed source")
            if r["added_in"] != "0.2" and not r.get("addition_justification"):
                raise ValueError(f"{r['id']}: interventions added after v0.2 need addition_justification")
        miss = [f for f in REQUIRED if f not in r]
        if miss:
            raise ValueError(f"{r.get('id')}: missing fields {miss}")
        if r["id"] in ids:
            raise ValueError(f"duplicate id {r['id']}")
        ids.add(r["id"])
        for p in r["targets_patterns"] + r["deprioritise_if"]:
            if p not in PATTERN_LABELS:
                raise ValueError(f"{r['id']}: unknown pattern {p}")
        for c in r["target_constructs"]:
            if c not in CONSTRUCTS:
                raise ValueError(f"{r['id']}: unknown construct {c}")
        for d in r["domains"]:
            if d != "any" and d not in DOMAINS:
                raise ValueError(f"{r['id']}: unknown domain {d}")
        if r["evidence_status"] not in EVIDENCE_STATUS:
            raise ValueError(f"{r['id']}: evidence_status must be one of {EVIDENCE_STATUS}")
        for e in r["evidence"]:
            m = [f for f in EVIDENCE_FIELDS if f not in e]
            if m:
                raise ValueError(f"{r['id']}: evidence entry missing {m}")
            if e["design"] not in DESIGNS:
                raise ValueError(f"{r['id']}: design must be one of {sorted(DESIGNS)}")
        if r["evidence_status"] != "none" and not r["evidence"]:
            raise ValueError(f"{r['id']}: status {r['evidence_status']} needs at least one evidence entry")
        if r["evidence"] and r["evidence_status"] == "none":
            raise ValueError(f"{r['id']}: has evidence but status is 'none'")
        if r["evidence_status"] == "contextually_applicable":
            a = r["applicability"]
            if not (a.get("setting") and a.get("assessed_by") and a.get("date")):
                raise ValueError(f"{r['id']}: contextually_applicable needs applicability setting, assessed_by and date")
