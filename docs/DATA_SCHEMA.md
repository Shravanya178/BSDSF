# BSDSF input schema

BSDSF reads **one row per respondent** from a CSV or XLSX file. Column names are fixed by
`config/instrument.yaml`; the defaults are listed below. `python -m bsdsf template --out my_template.csv`
writes an empty file with every column, and `python -m bsdsf validate --data my_data.csv` checks a file
before analysis.

No personal identifiers are needed or used. Do not put names, e-mail addresses, phone numbers,
student numbers or exact timestamps in the input file. If you start from a raw form export, use
`python -m bsdsf prepare`, which keeps only instrument columns (see the end of this page).

## Required columns

| Column | Type | Values | Notes |
|---|---|---|---|
| `Q9`-`Q10` | number | 0-5 | K, self-perceived sustainability knowledge |
| `Q11`-`Q23` | number | 0-5 | A, sustainability attitude |
| `Q24`-`Q27` | number | 0-5 | W, willingness to act |
| `Q28`-`Q33` | number | 0-5 | B, self-reported sustainable behaviour |
| `Q34`-`Q40` | number | 0-5 | SE, self-efficacy (`Q39`, `Q40` are adapted items) |

Blank cells are missing. A construct score is computed only when at least 75% of its items are
answered (`min_item_fraction`); otherwise it is missing and every rule that needs it reports
`insufficient_information`.

## Context columns (recommended)

Each cell holds the answer label **or** its integer code. Blank means no information, never 0.

| Columns | Labels (code) |
|---|---|
| `access_waste`, `access_water`, `access_transport`, `access_reuse`, `access_products` | Not available (0), Difficult to get (1), Accessible (2), Easily accessible (3) |
| `control_waste`, `control_transport`, `control_electricity`, `control_water`, `control_food`, `control_purchasing` | No control (0), Very little control (1), Some control (2), Complete control (3) |
| `barriers_time`, `barriers_effort`, `barriers_routine`, `barriers_cost`, `barriers_facilities`, `barriers_control`, `barriers_information`, `barriers_support` | Not at all (0), Slightly (1), Moderately (2), Considerably (3), Extremely (4), Not applicable (missing) |
| `exposure_raw` | Comma-separated list of the ticked sources, e.g. `Workshops or seminars, Online content or social media` |

Exposure sources: Formal academic courses or subjects; Workshops or seminars; College sustainability
campaigns or initiatives; Student clubs or volunteering activities; Online content or social media;
Workplace or internship training; Personal reading or self-learning; Other. Instead of `exposure_raw`
you may supply `exposure_1` ... `exposure_8` as 0/1 columns in that order. An optional explicit `None`
option means no exposure; `None` ticked together with a source is flagged.

A missing context column is allowed: the framework then reports the related context patterns as
`insufficient_information` rather than assuming no constraint.

## Optional columns

| Column | Use |
|---|---|
| `respondent_id` | Any unique, non-identifying code. Generated (`R0001`, ...) when absent. |
| `open_knowledge` | Free-text answer to the open-ended item (Q8). Used only for the preliminary keyword first pass and the human coding sheet. |
| any other column | Kept. Name it with `--group-col` (groups to describe and compare) or `--cluster-col` (cluster-robust standard errors in domain models). |

Groups with fewer than 5 respondents are not reported, and counts below 5 are suppressed in
prevalence tables.

## Using a different questionnaire

Copy `config/instrument.yaml`, edit item codes, scale range, category labels or exposure sources,
and pass `--config my_instrument.yaml` to every command. The five construct codes (K, A, W, B, SE)
and the domain map in `bsdsf/bdm.py` (`DOMAINS`, which links context fields to behaviour items)
are part of the framework; change `DOMAINS` if your behaviour items differ.

## Converting a raw form export

`python -m bsdsf prepare --export raw_export.xlsx --out tidy.csv` expects question columns titled
`Q<n>. ...` and grid columns `Q<n>. ... [Row label]`. It keeps the construct items, the context grids
(Q41-Q43), exposure (Q44), the open-ended item (Q8) and the background questions listed under
`background` in the config. Every other column, including e-mail addresses and timestamps, is
dropped. Keep the raw export outside this repository.
