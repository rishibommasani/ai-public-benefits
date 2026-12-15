# Public Opinion

Analyzes how current users rate the current and future impact of their AI chatbot use, and
what is associated with the current rating.

## File Structure

```
aibenefits/analysis/public_opinion/
├── README.md
├── data.py                       ratings scored 1–5; model regressors
├── run_overall_opinion.py        current and future impact ratings
└── run_opinion_predictors.py     predictors of the current rating
```

## Usage

```bash
uv sync

# Whole section: builds the samples if needed, then runs every step below
scripts/public_opinion.sh

# Current and future impact ratings (default --sample: core_sample.csv)
uv run python -m aibenefits.analysis.public_opinion.run_overall_opinion [--sample PATH] [--out-dir DIR]

# Predictors of the current rating (default --sample: regression_sample.csv)
uv run python -m aibenefits.analysis.public_opinion.run_opinion_predictors [--sample PATH] [--out-dir DIR]

# Figures from results/ -> outputs/figures/
uv run python -m aibenefits.report.figures.public_opinion [STEM ...]

# Macros for the numbers in the manuscript, from results/ -> outputs/latex_macros/public_opinion/
uv run python -m aibenefits.report.latex_macros.public_opinion
```

## Analysis Details

| Analysis | File | Methods |
|---|---|---|
| Current and future impacts | `run_overall_opinion.py` | Ratings scored 1 (strongly negative) to 5 (strongly positive); distributions, agreement and current × future cross-tab; ordinal logit of the future rating on the current one (neutral reference) if proportional odds holds by a likelihood-ratio test, otherwise OLS of the 1–5 scores |
| Predictors of current impact | `run_opinion_predictors.py` | Users of the three largest chatbots (ChatGPT, Gemini, Claude); nested OLS (HC3) of the current rating on one common sample: demographics → + usage (linear frequency and weekly-time scores, number of domains) → + most-used chatbot (ChatGPT reference) → + standardized CBI; Shapley–Owen shares of the full model's R²; joint Wald test per predictor, BH within each block, and each added block as one more family |
