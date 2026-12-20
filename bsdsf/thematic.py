"""Keyword-assisted FIRST PASS for the open-ended knowledge item (Q8).

This is a coding aid, not a final analysis. Following the instrument author's
advice, the open response is analysed thematically and reported as counts and
percentages. Final codes must come from two human coders using the codebook
below, with agreement reported (Cohen's kappa) and disagreements resolved.
The automated pass only proposes codes for coders to accept or reject."""
from __future__ import annotations
import re
import pandas as pd

CODEBOOK = {
    "INTERGEN": ("Intergenerational or long-term framing (future generations, long run)",
                 r"future|generation|long[- ]?term|long run|tomorrow|survive"),
    "ENV": ("Environment, nature, planet, pollution or climate",
            r"environment|enviro|nature|natural|planet|earth|ecolog|eco[- ]?friendly|pollut|climate|carbon|green|biodiversity|ecosystem|tree|plant(s|ing)?\b|animal|forest|wildlife|global warming"),
    "RES": ("Responsible or efficient resource use (energy, water, food, materials)",
            r"resource|conserv|energy|water|deplet|exhaust|wisely|efficient|using less|use less|unnecessary|scarce|fuel|optimum|finite|overconsum|over consum|only what we need|as much as needed|carefully|balanced way|\bsav(e|ing)\b"),
    "WASTE": ("Waste reduction, reuse, recycling, plastic",
              r"wast(e|ing|eful)|reus|re-us|recycl|plastic|zero waste|\breduc(e|ing)\b.*(waste|plastic|consum)|segregat|throw|using (thing|things)? ?again|used multiple times"),
    "SOC": ("Social dimension: equity, society, well-being, fairness",
            r"social|socio|society|equity|equit|fair|well[- ]?being|communit|humans|inequal|other people"),
    "ECON": ("Economic dimension",
             r"econom|financial|money|profit|afford|growth|expense|\\broi\\b"),
    "PERSONAL": ("Everyday choices, lifestyle or habits",
                 r"daily|everyday|day-to-day|lifestyle|habit|choice|mindful|way of living|living responsibl"),
    "CONTINUITY": ("Sustaining or maintaining something over time (general durability sense)",
                   r"sustains|ongoing|continu|lasting|last longer|long period|maintain|preserv|over time"),
    "VALUE_ONLY": ("States that sustainability is important without saying what it means",
                   r"^\W*(it'?s |it is |a )?(very )?(important|essential|necessary|crucial)( factor| thing| topic)?\W*$"),
}
UNINFORMATIVE = r"^\W*$|^(na|nothing|idk|i do not know|i don.?t know|not sure.*|no idea|not really sure.*|yes|no|\.|-)\W*$"
NON_SUSTAINABILITY = r"career|dream|personal goal|own money|earning"


def first_pass(text: pd.Series) -> pd.DataFrame:
    t = text.fillna("").astype(str).str.strip()
    low = t.str.lower()
    import warnings; warnings.filterwarnings("ignore", "This pattern is interpreted")
    out = pd.DataFrame(index=t.index)
    out["UNINFORMATIVE"] = low.str.match(UNINFORMATIVE) | (low.str.len() <= 3) | low.str.fullmatch(r"[a-z]{3,6}") & ~low.str.contains(r"[aeiou]{1}.*[aeiou]")
    out["NON_SUSTAINABILITY_MEANING"] = low.str.contains(NON_SUSTAINABILITY) & ~low.str.contains("environment|nature|resource|future generation")
    for code, (_, pat) in CODEBOOK.items():
        out[code] = low.str.contains(pat) & ~out["UNINFORMATIVE"] & ~out["NON_SUSTAINABILITY_MEANING"]
    out["THREE_PILLARS"] = out["ENV"] & out["SOC"] & out["ECON"]
    content = [c for c in CODEBOOK if c != "VALUE_ONLY"]
    out["n_themes"] = out[content].sum(axis=1)
    out["NO_CODE"] = (out["n_themes"] == 0) & ~out["UNINFORMATIVE"] & ~out["NON_SUSTAINABILITY_MEANING"] & ~out["VALUE_ONLY"]
    return out


def codebook_table() -> pd.DataFrame:
    return pd.DataFrame([(k, v[0], v[1]) for k, v in CODEBOOK.items()], columns=["code", "definition", "seed_keywords"])
