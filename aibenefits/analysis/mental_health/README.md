# Mental Health

Analyzes emotional and mental health (EMH) impacts: who uses chatbots for EMH, what chatbots
replace for EMH, who reports each EMH benefit and harm, and how EMH benefits and harms
co-occur.

## File Structure

```
aibenefits/analysis/mental_health/
├── README.md
├── data.py                  variables and model covariates
└── run_mental_health.py     EMH use, substitutes, benefits and harms
```

## Usage

```bash
uv sync

# Whole section: builds the samples if needed, then runs every step below
scripts/mental_health.sh

# EMH use, substitutes, benefits and harms (default --descriptive-sample: core_sample.csv, --sample: regression_sample.csv)
uv run python -m aibenefits.analysis.mental_health.run_mental_health [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Figures from results/ -> outputs/figures/
uv run python -m aibenefits.report.figures.mental_health [STEM ...]

# Tables from results/ -> outputs/latex_tables/mental_health/
uv run python -m aibenefits.report.latex_tables.mental_health [STEM ...]

# Macros for the numbers in the manuscript, from results/ -> outputs/latex_macros/mental_health/
uv run python -m aibenefits.report.latex_macros.mental_health
```

## Analysis Details

| Analysis | File | Methods |
|---|---|---|
| Who uses chatbots for EMH | `run_mental_health.py` | Predictor descriptives by EMH use; one unadjusted test per predictor (Fisher's exact, chi-square or Fisher–Freeman–Halton), BH across predictors; nested logits: (1) demographics and chatbot (Meta AI, Grok and Other pooled), (2) + usage, (3) + the 9 other household activities; joint Wald test per covariate in (3), BH within user and within usage features; likelihood-ratio tests between models as one more family; separated levels set aside by the shared rule (`utils/stats.py`) |
| Substitutes | `run_mental_health.py` | Frequency of each substitute among EMH users; exact McNemar tests for each pair of substitutes, and of EMH against each other activity a user uses; BH within each family |
| Benefit and harm predictors | `run_mental_health.py` | For each EMH benefit and harm, as for EMH use, with EMH use added to every model; BH pooled across outcomes |
| Benefit-harm coupling | `run_mental_health.py` | Frequencies, co-occurrence and combinations of EMH benefits and harms, overall and among EMH users; Fisher's exact test and phi for each benefit × harm pair, BH across pairs; logit of each harm on all benefits, unadjusted and adjusted for the number of non-EMH effects, BH within each model set |
