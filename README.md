# BSDSF: Behavioural Sustainability Decision Support Framework

[![tests](https://github.com/Shravanya178/BSDSF/actions/workflows/tests.yml/badge.svg)](https://github.com/Shravanya178/BSDSF/actions/workflows/tests.yml)
![version](https://img.shields.io/badge/version-1.0.0-blue) ![license](https://img.shields.io/badge/license-MIT-green)

BSDSF is a reproducible, rule-based and explainable decision-support framework for sustainability
behaviour in higher education. From questionnaire answers it builds:

1. a five-construct **Behavioural Sustainability State Vector (BSSV)**: knowledge (K), attitude (A),
   willingness (W), self-reported behaviour (B) and self-efficacy (SE);
2. a separate **contextual profile**: access to facilities, personal control, practical barriers and
   exposure to sustainability activities;
3. a **Behavioural Diagnosis Matrix (BDM)** of indicative patterns, flagged only when a construct
   contrast exceeds what measurement error alone would produce;
4. a **shortlist of candidate interventions** from an evidence-graded Intervention Knowledge Base
   (IKB 1.0), with the reason for every option kept or rejected.

> **What BSDSF is not.** It does not predict behaviour change and does not show that any
> intervention works. "Diagnosis" means computational pattern interpretation, never a clinical or
> psychological diagnosis. Every output is a candidate for human review.
>
> **IKB status.** IKB 1.0 is **evidence-informed (research-informed), not validated**. Its sources
> were checked at record or abstract level; none has yet been reviewed in full text, so every record
> has evidence status `identified`.

This repository contains the complete framework code, the instrument configuration, the IKB, the
statistical analysis, tests and a **synthetic** demonstration dataset. **It contains no survey
data.** The framework runs on any dataset that follows the documented input schema.

---

## Contents
- [How it works](#how-it-works)
- [Quick start with the synthetic demo](#quick-start-with-the-synthetic-demo)
- [Running BSDSF on your own data](#running-bsdsf-on-your-own-data)
- [Outputs](#outputs)
- [Reproducibility](#reproducibility)
- [Repository layout](#repository-layout)
- [Data availability and privacy](#data-availability-and-privacy)
- [Limitations](#limitations)
- [How to cite](#how-to-cite)
- [References](#references)

## How it works

```mermaid
flowchart LR
    A[Questionnaire responses<br/>tidy CSV/XLSX] --> V[Validate schema]
    V --> S[BSSV<br/>K, A, W, B, SE item means]
    V --> C[Contextual profile<br/>access, control, barriers, exposure]
    S --> Q[Measurement quality<br/>alpha, CFA ML + WLSMV]
    S --> CAL[Calibration<br/>reference means, SDs, reliabilities]
    CAL --> BDM[Behavioural Diagnosis Matrix<br/>indicative patterns]
    C --> BDM
    BDM --> DSL[Decision Support Layer<br/>rule-based matching, modes A/B/C]
    IKB[(IKB 1.0<br/>13 interventions)] --> DSL
    C --> DSL
    DSL --> OUT[Explained shortlist per respondent<br/>+ cohort aggregates + sensitivity]
```

| Layer | Rule (full detail in [docs/METHODS.md](docs/METHODS.md)) | Code |
|---|---|---|
| BSSV | Construct score = mean of its items (0 to 5); computed when at least 75% of items are answered; normalised score and scale-range gap | `bsdsf/scoring.py` |
| Context | Typed, direction-aware fields, never summed into one score; blank or "Not applicable" is missing, not zero | `bsdsf/context.py` |
| BDM | Construct pattern flagged when the standardised contrast exceeds `1.96 * sqrt((1 - r_a) + (1 - r_b))` (reliable-difference criterion); context patterns for low access, low control, strong barriers, no organised exposure; missing inputs give `insufficient_information` | `bsdsf/bdm.py` |
| Matching | Options must address a detected pattern and meet their context prerequisites; ordered by context fit, evidence status and number of matched patterns; top three shortlisted, all reasons recorded | `bsdsf/matching.py` |
| IKB | 13 interventions with BCW function, COM-B component, prerequisites, risks, evidence class and references | `ikb/interventions.yaml` |

Three matching modes support a controlled comparison of what context adds:

| Mode | Patterns used | Context prerequisites checked |
|---|---|---|
| `A_score_only` | construct patterns | no |
| `B_context_filtered` | construct patterns | yes |
| `C_context_enriched` | construct and context patterns | yes |

## Quick start with the synthetic demo

Requirements: Python 3.11 or later. R 4.3 or later with `lavaan` and `semTools` is optional (ordinal
CFA); without R the rest of the pipeline runs and the R step is reported as skipped.

```bash
git clone https://github.com/Shravanya178/BSDSF.git
cd BSDSF
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                                         # optional: adds the `bsdsf` command

python -m pytest -q                                      # 43 tests: components, scenarios, end-to-end
python -m bsdsf run --data examples/synthetic_demo_responses.csv --out results/demo --group-col site
python -m bsdsf report --records results/demo/framework/individual_records.jsonl --id SYN0001 --out results/demo/SYN0001.md
```

`examples/synthetic_demo_responses.csv` has 300 rows generated by `bsdsf/synthetic.py` from
arbitrary illustrative parameters. It is **not derived from any real survey**, every row is marked
`SYNTHETIC` in the `data_origin` column, and results computed from it are not findings.

Optional R setup for the WLSMV CFA:

```r
install.packages(c("lavaan", "semTools"))
```

## Running BSDSF on your own data

1. **Get the template.** `python -m bsdsf template --out my_data.csv` writes the expected columns.
   The schema is documented in [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md).
2. **Or convert a form export.** `python -m bsdsf prepare --export raw_export.xlsx --out my_data.csv`
   keeps only instrument columns and drops e-mail addresses, timestamps and every other column.
3. **Validate.** `python -m bsdsf validate --data my_data.csv` lists missing columns, out-of-range
   values and unmapped categories.
4. **Run.**

   ```bash
   python -m bsdsf run --data my_data.csv --out results/my_study \
       [--group-col <column>] [--cluster-col <column>] [--calibration frozen.json] \
       [--config my_instrument.yaml] [--ikb my_interventions.yaml] [--no-r]
   ```

| Option | Effect |
|---|---|
| `--group-col` | Describe and compare groups in this column (pre-specify it). Groups with fewer than 5 respondents are not reported. |
| `--cluster-col` | Cluster-robust standard errors in the domain models (for example by institution; use only with many clusters). |
| `--calibration` | Apply a frozen calibration file from an earlier run, so new respondents are read against the same reference sample. Without it, calibration is fitted on the data and saved. |
| `--config` | A different instrument map (items, scale, category labels, exposure sources). |
| `--ikb` | A different or extended intervention knowledge base; it is validated before use. |
| `--no-r`, `--no-sensitivity`, `--no-figures` | Skip those steps. |

Other commands: `review-packet` and `review-analyse` for the blinded expert review
([protocol](docs/EXPERT_REVIEW_PROTOCOL.md)); `ikb-export` to export the IKB as a CSV appendix;
`synthetic` to generate more synthetic data.

The library can also be used directly:

```python
from bsdsf.io import load_config, load_responses
from bsdsf.scoring import bssv
from bsdsf.context import encode_context
from bsdsf.bdm import Calibration, build_bdm
from bsdsf.ikb import load_ikb
from bsdsf.matching import match

cfg = load_config()
df = load_responses("my_data.csv", cfg)
scores, ctx = bssv(df, cfg), encode_context(df, cfg)
cal = Calibration.load("results/my_study/framework/calibration.json")
record = build_bdm(scores.iloc[0], ctx.iloc[0], cal)
result = match(record, load_ikb())
print(record["pattern_codes"], [x["name"] for x in result["shortlist"]])
```

## Outputs

All outputs go to the `--out` folder (ignored by git).

| Path | Contents |
|---|---|
| `00_run_manifest.json` | Input and config SHA-256, IKB version, seed, package versions |
| `00_validation_report.json` | Schema check |
| `empirical/E01`-`E02` | Item analysis; reliability (alpha with bootstrap CI, omega, AVE) |
| `empirical/cfa/` | ML CFA fit, loadings, factor correlations, HTMT, residuals; WLSMV CFA (three models) when R is available |
| `empirical/E03`-`E06` | Construct descriptives, correlations, within-person contrasts (W-B, A-B, SE-B, K-W), group comparisons |
| `empirical/E07`-`E08` | Context prevalence with Wilson CIs; domain models |
| `framework/calibration.json` | Versioned reference parameters |
| `framework/individual_records.jsonl` | Full BDM and matching record per respondent and mode, with explanations |
| `framework/*.csv` | Mode summary and comparison, pattern prevalence, intervention frequency, rejection reasons, sensitivity analyses |
| `qualitative/` | Codebook, PRELIMINARY keyword first pass, human coding sheet for two coders |
| `figures/` | Construct means, context constraints, BDM patterns, mode comparison |
| `summary.json` | Key results in one file |

Intervention frequencies describe what the rules returned; they are not evidence of effectiveness.

## Reproducibility

- **Deterministic.** A fixed seed (20261220) drives every bootstrap and sampling step; two runs on the
  same input produce byte-identical outputs (tested).
- **Locked results.** `tests/expected_synthetic.json` fixes construct means, alphas, mode comparison and
  a hash of every mode C shortlist on the synthetic demo; any change to scoring, rules or IKB that moves
  them fails the tests.
- **Traceable runs.** Each run writes a manifest with the SHA-256 of the input, configuration and IKB.
- **Versions.** Tested with Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, statsmodels 0.15.0,
  scikit-learn 1.10.0, matplotlib 3.11.2, R 4.5.3, lavaan 0.7.2 and semTools 0.5.9
  (`requirements-lock.txt`). Continuous integration runs the tests on Python 3.11 and 3.13.
- **Tests (43).** Unit tests for each component, scenario tests of the engine's logic (for example,
  prompts are rejected where no facilities exist; an effort barrier selects default change; missing
  context is reported rather than ignored), and end-to-end tests of the full pipeline, frozen
  calibration, input validation, the form-export adapter and the expert-review packet.

## Repository layout

| Path | Contents |
|---|---|
| `bsdsf/` | Library and CLI: `io`, `scoring`, `context`, `bdm`, `ikb`, `matching`, `psychometrics`, `cohort`, `thematic`, `pipeline`, `report`, `review_packet`, `expert_review`, `synthetic`, `cli` |
| `config/instrument.yaml` | Instrument map: items per construct, scale, context coding, exposure sources |
| `ikb/` | `interventions.yaml` (engine input), `references.yaml`, `EVIDENCE_CLASSES.md`, `SEARCH_STRATEGY.md`, `IKB_v1.0_summary.csv` |
| `R/cfa_lavaan.R` | Ordinal CFA (WLSMV) with sensitivity models |
| `docs/` | `METHODS.md`, `DATA_SCHEMA.md`, `EXPERT_REVIEW_PROTOCOL.md`, `data_template.csv` |
| `examples/` | Synthetic demonstration dataset |
| `tests/` | `test_components.py`, `test_pipeline.py`, `expected_synthetic.json` |

## Data availability and privacy

The survey data analysed in the accompanying articles are **not included** in this repository and are
not publicly available. They are held by the authors; requests can be made to the corresponding author.
Everything in this repository runs on the synthetic demonstration data or on data you supply.

When you use BSDSF on your own data:
- keep raw exports and analysis files outside the repository (`data/`, `results/` and all CSV files
  other than the synthetic demo and templates are git-ignored);
- use non-identifying respondent codes; `prepare` drops e-mail addresses and timestamps;
- review open-text answers and institution names for indirect identification before sharing any output;
- report no group or count smaller than five (enforced in the group-level tables).

## Limitations

- Self-reported, cross-sectional input: patterns are hypotheses for review, not explanations of behaviour.
- K is self-perceived knowledge (two self-rating items), not tested knowledge.
- Construct patterns are relative to the calibration sample and assume classical test theory with
  independent errors.
- Behaviour is measured only for the waste and products domains in the default instrument; access to
  water, transport and reuse is treated as an opportunity constraint only.
- IKB 1.0 is evidence-informed, not validated: full-text review, a reproducible database search and
  institution-specific applicability assessment are still required (`ikb/SEARCH_STRATEGY.md`).
- The open-ended keyword pass is preliminary; final codes need two independent human coders.
- The expert review is formative and evaluates output quality, not intervention effectiveness.

## How to cite

Please cite the software using [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository"
button), together with the accompanying article once published. Please also cite the instrument the
default configuration is built on (Salahange et al., 2024).

## Licence

Code: MIT ([LICENSE](LICENSE)). Cited works in the IKB remain the property of their authors and publishers.

## References

- Crawford, J. R., Howell, D. C., & Garthwaite, P. H. (1998). Payne and Jones revisited: Estimating the
  abnormality of test score differences using a modified paired samples t test. *Journal of Clinical and
  Experimental Neuropsychology, 20*(6), 898-905. https://doi.org/10.1076/jcen.20.6.898.1112
- Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for assessing discriminant validity in
  variance-based structural equation modeling. *Journal of the Academy of Marketing Science, 43*, 115-135.
- Michie, S., van Stralen, M. M., & West, R. (2011). The behaviour change wheel: A new method for
  characterising and designing behaviour change interventions. *Implementation Science, 6*, 42.
  https://doi.org/10.1186/1748-5908-6-42
- Payne, R. W., & Jones, H. G. (1957). Statistics for the investigation of individual cases. *Journal of
  Clinical Psychology, 13*(2), 115-121.
- Salahange, L., Sánchez-Martín, J., Dávila-Acedo, M. A., & Cañada-Cañada, F. (2024). A new validated
  instrument to assess sustainability perception among university students. *Discover Sustainability, 5*,
  400. https://doi.org/10.1007/s43621-024-00623-6
- Intervention evidence: see [`ikb/references.yaml`](ikb/references.yaml).
