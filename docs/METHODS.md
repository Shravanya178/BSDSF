# BSDSF methods: what the code computes

This page documents every rule the implementation applies, so that a reader can check the code
against the paper. Section numbers follow the pipeline order in `bsdsf/pipeline.py`.

## 1. Behavioural Sustainability State Vector (BSSV)

For respondent *s* and construct *k* in {K, A, W, B, SE}:

- Raw score `S_k` = mean of the answered items of *k* (not the sum), after any reverse coding.
  Missing when fewer than 75% of the items are answered.
- Normalised score `N_k = (S_k - min) / (max - min)` and scale-range gap `G_k = 1 - N_k`.
- Behaviour Change Vector (when follow-up data exist): `BCV = BSSV_followup - BSSV_baseline`
  (`bsdsf.scoring.bcv`). Observed change only; it does not show that any intervention caused it.

Code: `bsdsf/scoring.py`.

## 2. Contextual profile C_s

Access, control and barrier answers are coded on their own ordinal scales and kept as separate,
direction-aware fields. They are never summed into a single context or barrier score. A blank or
"Not applicable" answer is missing information, not zero. Code: `bsdsf/context.py`.

## 3. Measurement quality

- Cronbach's alpha per construct with a percentile bootstrap 95% CI (2,000 resamples);
  Spearman-Brown for the two-item construct; corrected item-total correlations; alpha if item deleted.
- Five-factor CFA by maximum likelihood on Pearson covariances (approximation), with CFI, TLI, RMSEA
  (90% CI), SRMR, standardised loadings, factor correlations, omega, AVE and HTMT.
- Reference estimator: ordinal CFA (WLSMV on polychoric correlations) in R lavaan, `R/cfa_lavaan.R`,
  with two sensitivity models (attitude split into values and threats with one correlated residual;
  self-efficacy without the adapted items Q39, Q40). Run automatically when `Rscript` is available.

## 4. Descriptive and group-level analyses

- Construct means with t-based 95% CIs, overall and per group (`--group-col`).
- Spearman correlations between constructs, Fisher-z CI with Bonett-Wright standard error.
- Within-person contrasts W-B, A-B, SE-B, K-W: mean difference, bootstrap CI, d_z, Wilcoxon
  signed-rank test, Holm correction within group.
- Group comparison (every pair of groups with n >= 5): Welch t, Brunner-Munzel, Hedges' g with
  bootstrap CI, Holm over the five constructs. Measurement invariance is not tested by the code;
  test it before interpreting group differences in means.
- Context prevalence: low access (code <= 1), low control (<= 1), strong barrier (>= 3), exposure
  source ticked, with Wilson 95% CIs and suppression of counts below 5.
- Domain models (exploratory unless pre-registered): for each domain whose behaviour is measured
  (waste: Q28, Q30; products: Q29, Q33), OLS of the domain behaviour mean on centred K, A, W, SE,
  without and with that domain's access and control. HC3 standard errors, or cluster-robust
  standard errors with `--cluster-col` (use only with many clusters).

## 5. Calibration

The Behavioural Diagnosis Matrix reads each respondent against a reference sample. The calibration
stores the reference construct means, SDs, reliabilities (alpha) and the sorted distribution of each
standardised contrast. By default it is fitted on the dataset being analysed and written to
`framework/calibration.json`. Pass `--calibration <file>` to apply a frozen, versioned calibration to
new respondents so that they are read against the same reference.

## 6. Behavioural Diagnosis Matrix (BDM)

"Diagnosis" means computational pattern interpretation only, never a clinical or psychological
diagnosis.

**Construct patterns (indicative).** For a contrast between construct sides *a* and *b* (a side can be
the mean of several constructs), with `z_k = (S_k - mean_k) / sd_k`:

    flag if  (z_a - z_b) > z * sqrt( e_a + e_b )   and the raw difference is positive

where `e` is the error variance of a side, `(1 - r_k)` for one construct and
`sum(1 - r_k) / m^2` for the mean of *m* constructs, *r* is reliability and `z = 1.96`. This is the
reliable-difference criterion for two standardised scores (Payne and Jones, 1957; Crawford, Howell and
Garthwaite, 1998) under classical test theory with independent errors. The raw difference and the
respondent's percentile in the reference distribution are always reported as descriptive information.

| Code | Contrast |
|---|---|
| WB_CONTRAST | W above B |
| AB_CONTRAST | A above B |
| KW_CONTRAST | K above W |
| SEB_CONTRAST | SE above B |
| K_BELOW_OTHERS | mean of A, W, B, SE above K |

**Context patterns.**

| Code | Rule |
|---|---|
| ACCESS_CONSTRAINT | access code <= 1 in any domain (domain listed, labelled behaviour-linked or opportunity-only) |
| CONTROL_CONSTRAINT | control code <= 1 in any domain |
| STRONG_BARRIER | any barrier code >= 3 (barriers listed) |
| LOW_ORGANISED_EXPOSURE | no workshops, campaigns or clubs reported |

A rule whose inputs are missing reports `insufficient_information`; it never silently finds nothing.
Code: `bsdsf/bdm.py`.

## 7. Decision Support Layer: R_s = f(BDM_s, C_s, IKB)

Rule-based and transparent; no learned weights. For each intervention in the IKB:

1. It must address at least one detected pattern (a STRONG_BARRIER match needs a matching barrier;
   an ACCESS_CONSTRAINT match needs a shared domain).
2. Context prerequisite check: every `requires` condition (e.g. `access >= 2` for prompts at existing bins)
   must hold in at least one of its domains; otherwise it is rejected with the reason.
3. Optional minimum evidence status.
4. Ordering, lexicographic: not deprioritised by the respondent's context; evidence status;
   number of matched patterns plus barriers; id. The top three form the shortlist; the rest are
   "also retained". Every kept and rejected option carries its reasons, mechanism (BCW function,
   COM-B component), evidence class, context match, risks and an uncertainty statement.

Three modes allow a controlled comparison:

| Mode | Patterns used | Context prerequisites checked |
|---|---|---|
| A_score_only | construct patterns only | no |
| B_context_filtered | construct patterns only | yes |
| C_context_enriched | construct and context patterns | yes |

Reported per mode: % empty shortlists, % insufficient information, mean options retained,
agreement between modes (same top option, Jaccard), and prerequisite violations in mode A
shortlists. Code: `bsdsf/matching.py`.

## 8. Sensitivity analyses

Each variant changes one rule and records how shortlists move relative to the base run:
S1 reliability = omega (from the WLSMV CFA) instead of alpha; S2 order by IKB evidence class;
S3 access constraint only for "Not available"; S4 strong barrier only for "Extremely";
S5 flag criterion z = 1.645.

## 9. Intervention Knowledge Base (IKB 1.0)

13 interventions in `ikb/interventions.yaml`, each with mechanism, COM-B component, target
patterns and barriers, domains, context prerequisites, deprioritisation rules, feasibility,
evaluation measures, risks and an evidence layer drawn from a registry of 19 checked references (`ikb/references.yaml`, which also holds the instrument and method sources). Evidence
classes are defined in `ikb/EVIDENCE_CLASSES.md` and the search strategy in `ikb/SEARCH_STRATEGY.md`.
IKB 1.0 is **evidence-informed (research-informed), not validated**: sources were checked at
record or abstract level, none was reviewed in full text, and every record has status `identified`.
The validator (`bsdsf/ikb.py`) refuses `reviewed` or `contextually_applicable` without a full-text
reviewed source and an applicability assessment.

## 10. Open-ended item

`bsdsf/thematic.py` proposes codes from a keyword codebook as a coding aid only. Output is labelled
PRELIMINARY. Final codes require two independent human coders using the codebook, per-category
Cohen's kappa and resolution of disagreements (`qualitative/human_coding_sheet.csv`).

## 11. Expert review (formative)

`python -m bsdsf review-packet` draws a blinded case sample and `review-analyse` analyses completed
rating sheets. Protocol: `docs/EXPERT_REVIEW_PROTOCOL.md`.
