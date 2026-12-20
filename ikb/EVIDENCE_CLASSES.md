# IKB 1.0 evidence classes

Defined on 20 Dec 2026 before any intervention was classified. A class describes how strong the
evidence is that the intervention's mechanism changes the target behaviour. It is not a forecast of
effect in any particular institution. The size of the expected effect is recorded separately
(`effect_summary`), so an intervention can have strong evidence of a very small effect.

| Class | Criteria |
|---|---|
| strong | A systematic review or meta-analysis showing a positive effect for the same behaviour category, plus at least one controlled field study of that behaviour; at least one study in a higher-education or comparable institutional setting. |
| moderate | At least one randomised or controlled field study on the same or a closely related behaviour, or a meta-analysis on the mechanism with small or heterogeneous effects. |
| preliminary | Only uncontrolled, single-site, small-sample or non-peer-reviewed studies of the same behaviour. |
| indirect | Evidence that the mechanism works, but only for a different behaviour or setting (for example energy feedback used to justify waste feedback). |
| theoretical | Support from theory or frameworks only (for example COM-B), or only risk evidence. |
| unverified | A source is cited but has not been checked against a scholarly record. |

Separate fields, always reported alongside the class:
- `context_match`: whether the evidence matches the behaviour, a higher-education setting and India.
- `evidence_type` per source: effectiveness, indirect, theoretical or risk.
- `verified_level` per source: record_or_abstract, secondary, full_text_available, researcher_supplied.
- `evidence_status` (spec field): none, identified, reviewed, contextually_applicable. IKB 1.0 sets
  every record with sources to **identified**, because no source was read in full text for its
  findings. **reviewed** requires a full-text reading by the research team; **contextually_applicable**
  further requires an applicability assessment for a named institution, with assessor and date.
  The validator enforces both rules.
