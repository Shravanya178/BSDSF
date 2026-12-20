# Expert review protocol (formative evaluation of BSDSF outputs)

This evaluates the quality of decision-support output as judged by experts. It is not evidence that
any intervention changes behaviour.

## Reviewers
Two or three people with sustainability, behavioural-science or campus-operations expertise, not
involved in building the framework. Each rates independently, without discussion.

## Cases (pre-specified, fixed seed 20261220)
`python -m bsdsf review-packet --framework <run>/framework --out <dir>` draws 30 respondents
(defaults; `--n-cases`, `--per-stratum`): 10 where all modes return options but A and C rank a
different option first; 10 where only mode C returns options; the rest at random. Each case shows
the respondent's construct means and context answers (no identifiers) and three shortlists labelled
X, Y, Z in random order. The mode key (`ANALYST_ONLY_mode_key.csv`) is withheld from reviewers.

## Rubric (one row per case and shortlist in `rating_sheet.csv`)
| Field | Scale | Applies to |
|---|---|---|
| holistic_relevance_1to5 (**primary**) | 1 not relevant to 5 highly relevant, judged for the shortlist as a whole | non-empty shortlists |
| no_candidate_appropriate_1to5 | 1 clearly wrong to return nothing to 5 clearly right | empty shortlists |
| feasibility_1to5 | 1 not feasible to 5 very feasible in the described context | non-empty |
| evidence_suitability_1to5 | 1 unsuitable to 5 well suited | non-empty |
| agree_with_explanation_1to5 | 1 strongly disagree to 5 strongly agree | all |
| any_prerequisite_violated_yes_no | yes / no | non-empty |

Anchors: 1 = clearly inappropriate; 3 = partly appropriate; 5 = what I would recommend.

## Analysis (`python -m bsdsf review-analyse`, fixed before rating)
- Unit: case. Ratings are averaged over reviewers for each case and mode.
- Primary: complete triplets (all three modes non-empty). Friedman test with Kendall's W;
  pairwise Wilcoxon signed-rank tests with Holm correction and matched-pairs rank-biserial r.
- Empty shortlists are never scored as lowest relevance: reported separately by mode.
- Sensitivity: decision-appropriateness score on all cases.
- Prerequisite violations: rate per mode, Cochran's Q, pairwise exact McNemar with Holm.
- Agreement: quadratic-weighted Cohen's kappa per reviewer pair; ICC(2,1) and ICC(2,k)
  (two-way random, absolute agreement) as supplementary.
- With 30 cases the test can detect only large differences between modes; results are formative.
