# Analytic samples

`build_samples.py` builds every sample the analyses read from the public survey file,
`data/public/nov_2026/survey_responses_public.csv` (committed). From the repo root, run it
before any analysis:

```bash
uv sync
scripts/build_samples.sh      # = uv run python -m aibenefits.sample.build_samples
```

## Input (`data/public/nov_2026/survey_responses_public.csv`, committed)

The November 2026 Qualtrics responses, answers as text (the export's choice text, not
numeric values), with the question text as a second header row. The team made it from the
raw exports, which only the team holds (`data/raw/<version>/`; never committed):

- **Rows**: the main-survey responses with a completion code (2,165), without those not
  approved on Prolific (−15) and the duplicate submission (−1), plus 17 never-users who
  finished the survey without a code: 2,166 rows.
- **Removed**: direct identifiers (IP address, location, Prolific and Qualtrics IDs), and
  the consent, progress and completion-code fields.
- **Coarsened**: the timestamps (dates only).
- **Kept**: the open-text answers, redacted.

`build_samples.py` gives each respondent a `respondent_id` (`P0001`, `P0002`, …: the
row of the public file). A private crosswalk, `nov_2026/public_crosswalk.csv` (held by the
team only, not in the repository), maps it to the Prolific ID for composite_index's GDP-B
validation, which takes it with `--crosswalk`.

## Steps

**Stage 1, the core-sample filters** (`build_samples.py`): responses in the public file
(2,166) → reCAPTCHA < 0.5 (−51; missing scores kept) → under 240 s (−9) → attention
check 1 (−50) → attention check 2 (−74) → neither a current nor a lapsed user (−8) →
**1,974 = 1,853 current + 121 lapsed**. The never-users are dropped by whichever of these
steps they fail first.

**Stage 2, the quality checks** (`quality_checks.py`). Each check is run on every
respondent; each sample applies some of them, in this order:

| Check | regression | lapsed |
|---|---|---|
| ticked "None of these" with another effect | ✓ | ✓ |
| ticked "did not do this before" with another substitute | ✓ | ✓ |
| left the effects questions blank | ✓ | ✓ |
| uses no personal-use domain | ✓ | — |
| left a usefulness rating blank | ✓ | ✓ |
| left a substitution question blank | ✓ | ✓ |
| missing a covariate (`codebook.COVARIATES`) | ✓ | — |
| respondents | current | current + lapsed |
| **n** | **1,707** | **1,916** (1,800 + 116) |

Counts for every step are in `data/processed/nov_2026/sample_flow.csv`.

## Outputs (`data/processed/nov_2026/`, not committed)

| File | n | Format | Read by |
|---|---|---|---|
| `core_sample.csv` | 1,853 | text; CBI columns | every section's descriptive statistics (census_comparison, adoption_benefits, composite_index, developers, mental_health, public_opinion) |
| `core_sample_with_lapsed.csv` | 1,974 | text; `lapsed_user`; CBI columns | lapsed_users (descriptive statistics) |
| `regression_sample.csv` | 1,707 | text; CBI columns | the models of composite_index, developers, mental_health, public_opinion (opinion predictors) |
| `lapsed_sample.csv` | 1,916 | text; `lapsed_user` | lapsed_users (models) |
| `sample_flow.csv` | — | dropped / remaining at each step of each sample | `aibenefits/report/latex_macros/samples.py` |
| `numbers_build_samples.csv` | — | the numbers the text quotes that `sample_flow.csv` does not hold (`build_samples.py`'s `quoted_numbers` section) | `aibenefits/report/latex_macros/samples.py` |

Every file has `respondent_id` and the open-text answers. Every sample holds the answers
as text, as in the Qualtrics export; a select-all answer is its options' texts joined by commas, and some
options contain commas, so split it with `codebook.selected` (whole-option matching),
never on commas. Rows keep the public file's order.

The CBI columns (`build_samples.py`) are `b1`, `b2`, `h`, `domains_used` and
`cbi = 1/2 * (b1/8 + b2/4) - h/11`. In the core files they are missing where the index
is not defined (an effects answer is not valid, or no activity is rated): 1,757 of the
1,853 current users have one.

**Descriptive statistics vs. models.** The models use the samples above with whole
respondents dropped by the checks. The descriptive statistics use the core files instead
and drop only an unusable *answer*: every sample carries the item-level validity columns
of `quality_checks.py` (`positive_effects_valid`, `negative_effects_valid`,
`substitutes_valid_<domain>`), and `analysis/utils/recode.py` sets the effects and
substitution variables to missing where they are False. Among the 1,853 current users,
1,850 positive-effects and 1,841 negative-effects answers are valid, and 6,251 of the
6,299 substitution answers. The validity columns and the matching quality checks are
built from the same answer-level rules, so they flag the same respondents.

Each section's run_* scripts read their samples with `pd.read_csv(path, low_memory=False,
float_precision="round_trip")` (round_trip, so the index columns are read back exactly)
and `data.recode()` adds the section's analysis variables, so the descriptive and model
samples are coded identically. A script that uses both takes `--descriptive-sample` (a
core file) and `--sample` (a model sample); a script that uses one takes `--sample` alone.

## Files

| File | What it does |
|---|---|
| `codebook.py` | survey questions, `CODEBOOK` (what each code means), `COVARIATES` |
| `quality_checks.py` | stage 2: the quality checks and the covariate check (respondent level), and the item-level validity of the effects and substitution answers |
| `build_samples.py` | reads the public file; stage 1 (the core-sample filters), the Consumer AI Benefits Index, and every sample; writes `data/processed/nov_2026/` |

The sections import the codebook as `aibenefits.sample.codebook`.
