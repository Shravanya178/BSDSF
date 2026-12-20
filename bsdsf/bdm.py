"""Behavioural Diagnosis Matrix (BDM): construct-level interpretation record.

'Diagnosis' means computational pattern interpretation only, never a clinical or
psychological diagnosis.

Construct contrasts
------------------
1. The raw contrast (e.g. W - B on the 0-5 anchors) is always reported as
   DESCRIPTIVE information. It is not claimed to be a reliable individual gap,
   because the constructs are distinct and their raw metrics are not proven
   comparable.
2. An INDICATIVE pattern is raised for human review only when the student's
   standardised contrast (z_a - z_b, both z-scored on the reference sample) is
   larger than measurement error alone would typically produce:
       |z_a - z_b| > 1.96 * sqrt((1 - r_aa) + (1 - r_bb))
   (reliable difference between two standardised scores, Payne and Jones, 1957;
   see Crawford, Howell and Garthwaite, 1998). This assumes classical test theory
   with independent errors. It says the student's relative position on a is
   higher than on b compared with peers; it does not establish an absolute gap.
3. The empirical percentile of the student's standardised contrast in the
   reference sample is reported, so reviewers can see how unusual it is.
4. Comparisons against the mean of several constructs include the error of that
   mean.
5. If any construct needed for a rule is missing, the rule reports
   'insufficient_information' instead of silently finding nothing.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd

from .scoring import CONSTRUCTS
from .psychometrics import cronbach_alpha

# Domains. behaviour_items lists form items that measure the behaviour in that
# domain. Where it is empty, a context answer is only an OPPORTUNITY CONSTRAINT:
# the survey does not measure the matching behaviour, so no behaviour link is claimed.
DOMAINS = {
    "waste": {"access": "access_waste", "control": "control_waste", "behaviour_items": ["Q28", "Q30"]},
    "products": {"access": "access_products", "control": "control_purchasing", "behaviour_items": ["Q29", "Q33"]},
    "reuse": {"access": "access_reuse", "control": "control_purchasing", "behaviour_items": []},
    "water": {"access": "access_water", "control": "control_water", "behaviour_items": []},
    "transport": {"access": "access_transport", "control": "control_transport", "behaviour_items": []},
}
ACCESS_CONSTRAINED = 1    # "Difficult to get" (1) or "Not available" (0)
CONTROL_CONSTRAINED = 1   # "Very little control" (1) or "No control" (0)
BARRIER_STRONG = 3        # "Considerably" (3) or "Extremely" (4)
ORGANISED_EXPOSURE = ["exposure_2", "exposure_3", "exposure_4"]  # workshops, campaigns, clubs

CONTRASTS = {  # code: (higher construct, lower construct or list for a mean)
    "WB_CONTRAST": ("W", ["B"]),
    "AB_CONTRAST": ("A", ["B"]),
    "KW_CONTRAST": ("K", ["W"]),
    "SEB_CONTRAST": ("SE", ["B"]),
    "K_BELOW_OTHERS": (["A", "W", "B", "SE"], ["K"]),
}


def link_type(domain: str) -> str:
    return "behaviour_linked" if DOMAINS[domain]["behaviour_items"] else "opportunity_only"


@dataclass
class Calibration:
    """Reference-sample quantities, stored so new respondents are read against the same reference."""
    mean: dict
    sd: dict
    reliability: dict
    n_reference: int
    contrast_reference: dict = field(default_factory=dict)  # code -> sorted standardised contrasts
    z: float = 1.96

    @classmethod
    def fit(cls, items: pd.DataFrame, scores: pd.DataFrame, cfg: dict) -> "Calibration":
        rel = {k: float(cronbach_alpha(items[cfg["constructs"][k]["items"]])) for k in CONSTRUCTS}
        mean = {k: float(scores[f"S_{k}"].mean()) for k in CONSTRUCTS}
        sd = {k: float(scores[f"S_{k}"].std(ddof=1)) for k in CONSTRUCTS}
        cal = cls(mean=mean, sd=sd, reliability=rel, n_reference=len(scores))
        Z = pd.DataFrame({k: (scores[f"S_{k}"] - mean[k]) / sd[k] for k in CONSTRUCTS})
        for code in CONTRASTS:
            d = Z.apply(lambda r: cal._zdiff(r.to_dict(), code), axis=1).dropna()
            cal.contrast_reference[code] = np.sort(d.to_numpy()).tolist()
        return cal

    version: str = "unversioned"

    def save(self, path, version: str, source: str) -> None:
        """Freeze the reference parameters in a versioned JSON file so new respondents are read against the same reference."""
        import json, datetime
        self.version = version
        json.dump({"version": version, "created": datetime.date.today().isoformat(), "reference_sample": source,
                   "n_reference": self.n_reference, "reliability_used": "cronbach_alpha", "z": self.z,
                   "mean": self.mean, "sd": self.sd, "reliability": self.reliability,
                   "contrast_reference": self.contrast_reference}, open(path, "w"), indent=1)

    @classmethod
    def load(cls, path) -> "Calibration":
        import json
        d = json.load(open(path))
        return cls(mean=d["mean"], sd=d["sd"], reliability=d["reliability"], n_reference=d["n_reference"],
                   contrast_reference=d["contrast_reference"], z=d["z"], version=d["version"])

    def with_reliability(self, rel: dict, version_suffix: str) -> "Calibration":
        """Copy with another reliability estimate (e.g. omega) for sensitivity analysis."""
        import copy
        c = copy.deepcopy(self); c.reliability = dict(rel); c.version = self.version + version_suffix
        return c

    def sem(self, k: str) -> float:
        return self.sd[k] * np.sqrt(1 - self.reliability[k])

    @staticmethod
    def _side(z: dict, side) -> float:
        side = side if isinstance(side, list) else [side]
        return float(np.mean([z[k] for k in side]))

    def _zdiff(self, z: dict, code: str) -> float:
        hi, lo = CONTRASTS[code]
        return self._side(z, hi) - self._side(z, lo)

    def error_sd(self, code: str) -> float:
        """SD of the standardised contrast due to measurement error only
        (independent errors; error variance of a mean of m constructs = sum(1-r)/m^2)."""
        hi, lo = CONTRASTS[code]
        def var(side):
            side = side if isinstance(side, list) else [side]
            return sum(1 - self.reliability[k] for k in side) / len(side) ** 2
        return float(np.sqrt(var(hi) + var(lo)))

    def threshold(self, code: str) -> float:
        return self.z * self.error_sd(code)


@dataclass
class Pattern:
    code: str
    label: str
    evidence: dict
    domains: list = field(default_factory=list)
    status: str = "indicative"   # indicative | insufficient_information


PATTERN_LABELS = {
    "WB_CONTRAST": "Willingness is relatively higher than self-reported behaviour (indicative)",
    "AB_CONTRAST": "Attitude is relatively higher than self-reported behaviour (indicative)",
    "KW_CONTRAST": "Self-perceived knowledge is relatively higher than willingness (indicative)",
    "SEB_CONTRAST": "Self-efficacy is relatively higher than self-reported behaviour (indicative)",
    "K_BELOW_OTHERS": "Self-perceived knowledge is relatively lower than the other constructs (indicative)",
    "ACCESS_CONSTRAINT": "Facilities reported as difficult to get or unavailable",
    "CONTROL_CONSTRAINT": "Little or no personal control over the decision",
    "STRONG_BARRIER": "A practical barrier rated considerably or extremely limiting",
    "LOW_ORGANISED_EXPOSURE": "No exposure to workshops, campaigns or clubs in the past 12 months",
}
CONSTRUCT_PATTERNS = [c for c in PATTERN_LABELS if c in CONTRASTS]
CONTEXT_PATTERNS = [c for c in PATTERN_LABELS if c not in CONTRASTS]


def build_bdm(student_scores: pd.Series, student_context: pd.Series, cal: Calibration,
              use_context: bool = True, context_triggers: bool | None = None) -> dict:
    """use_context: context is attached to the record (needed for prerequisite checks).
    context_triggers: whether context may raise patterns (defaults to use_context)."""
    context_triggers = use_context if context_triggers is None else context_triggers
    S = {k: student_scores.get(f"S_{k}", np.nan) for k in CONSTRUCTS}
    S = {k: (float(v) if pd.notna(v) else np.nan) for k, v in S.items()}
    Z = {k: (S[k] - cal.mean[k]) / cal.sd[k] for k in CONSTRUCTS}
    rec = {"constructs": {}, "contrasts": {}, "patterns": [], "insufficient_information": [],
           "limitations": [
               "Self-reported, cross-sectional data: patterns are hypotheses for review, not explanations.",
               "K is self-perceived knowledge (two self-rating items), not tested knowledge.",
               "Construct patterns are relative to the reference sample and indicative only.",
           ]}
    for k in CONSTRUCTS:
        if np.isnan(S[k]):
            rec["constructs"][k] = {"raw_mean": None, "status": "missing"}
            continue
        rec["constructs"][k] = {"raw_mean": S[k], "normalised": float(student_scores[f"N_{k}"]),
                                "scale_range_gap": float(student_scores[f"G_{k}"]),
                                "z_reference": Z[k], "sem": cal.sem(k),
                                "band95": (S[k] - 1.96 * cal.sem(k), S[k] + 1.96 * cal.sem(k))}
    for code, (hi, lo) in CONTRASTS.items():
        needed = (hi if isinstance(hi, list) else [hi]) + lo
        if any(np.isnan(S[k]) for k in needed):
            rec["insufficient_information"].append(code)
            rec["contrasts"][code] = {"status": "insufficient_information",
                                      "missing": [k for k in needed if np.isnan(S[k])]}
            continue
        raw = cal._side(S, hi) - cal._side(S, lo)
        zd = cal._zdiff(Z, code)
        thr = cal.threshold(code)
        ref = cal.contrast_reference.get(code, [])
        pct = float(np.searchsorted(ref, zd, side="right") / len(ref) * 100) if ref else None
        entry = {"raw_difference_descriptive": round(raw, 3), "standardised_difference": round(zd, 3),
                 "measurement_error_threshold": round(thr, 3), "sample_percentile": pct,
                 "status": "indicative" if (zd > thr and raw > 0) else "not_flagged"}
        rec["contrasts"][code] = entry
        if entry["status"] == "indicative":
            rec["patterns"].append(Pattern(code, PATTERN_LABELS[code], entry))

    if use_context:
        rec["context"] = {k: (None if pd.isna(v) else v) for k, v in student_context.items()}
    if context_triggers:
        def miss(col):
            v = student_context.get(col, np.nan)
            return v is None or pd.isna(v)
        acc_missing = [d for d, m in DOMAINS.items() if miss(m["access"])]
        acc = [d for d, m in DOMAINS.items() if not miss(m["access"]) and student_context[m["access"]] <= ACCESS_CONSTRAINED]
        if acc:
            rec["patterns"].append(Pattern("ACCESS_CONSTRAINT", PATTERN_LABELS["ACCESS_CONSTRAINT"],
                                           {d: {"value": int(student_context[DOMAINS[d]["access"]]), "link": link_type(d)} for d in acc}, acc))
        con = sorted({d for d, m in DOMAINS.items() if not miss(m["control"]) and student_context[m["control"]] <= CONTROL_CONSTRAINED})
        if con:
            rec["patterns"].append(Pattern("CONTROL_CONSTRAINT", PATTERN_LABELS["CONTROL_CONSTRAINT"],
                                           {d: {"value": int(student_context[DOMAINS[d]["control"]]), "link": link_type(d)} for d in con}, con))
        bar_cols = [c for c in student_context.index if str(c).startswith("barriers_")]
        bars = {c.replace("barriers_", ""): int(student_context[c]) for c in bar_cols
                if not miss(c) and student_context[c] >= BARRIER_STRONG}
        if bars:
            rec["patterns"].append(Pattern("STRONG_BARRIER", PATTERN_LABELS["STRONG_BARRIER"], bars))
        if all(miss(c) for c in bar_cols):
            rec["insufficient_information"].append("STRONG_BARRIER")
        if all(c in student_context.index and not miss(c) for c in ORGANISED_EXPOSURE):
            if all(student_context[c] == 0 for c in ORGANISED_EXPOSURE):
                rec["patterns"].append(Pattern("LOW_ORGANISED_EXPOSURE", PATTERN_LABELS["LOW_ORGANISED_EXPOSURE"], {}))
        else:
            rec["insufficient_information"].append("LOW_ORGANISED_EXPOSURE")
        if acc_missing:
            rec["insufficient_information"].append("ACCESS_CONSTRAINT:" + ",".join(acc_missing))
    rec["pattern_codes"] = [p.code for p in rec["patterns"]]
    rec["patterns"] = [asdict(p) for p in rec["patterns"]]
    rec["status"] = ("insufficient_information" if not rec["pattern_codes"] and rec["insufficient_information"]
                     else "patterns_found" if rec["pattern_codes"] else "no_pattern_detected")
    return rec
