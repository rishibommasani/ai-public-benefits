# Comparing Chatbots

Compares respondents by their most-used chatbot (ChatGPT, Gemini, Claude): who uses
each, how they use it, and what benefits they report.

## File Structure

```
aibenefits/analysis/developers/
├── README.md
├── data.py                     variables shared by the analyses
├── themes.py                   keyword rules coding open-ended answers
└── run_compare_chatbots.py     comparisons and models by most-used chatbot
```

## Usage

```bash
uv sync

# Whole section: builds the samples if needed, then runs every step below
scripts/developers.sh

# Comparisons and models by most-used chatbot (default --descriptive-sample: core_sample.csv, --sample: regression_sample.csv)
uv run python -m aibenefits.analysis.developers.run_compare_chatbots [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Figures from results/ -> outputs/figures/
uv run python -m aibenefits.report.figures.developers [STEM ...]

# Tables from results/ -> outputs/latex_tables/developers/
uv run python -m aibenefits.report.latex_tables.developers [STEM ...]

# Macros for the numbers in the manuscript, from results/ -> outputs/latex_macros/developers/
uv run python -m aibenefits.report.latex_macros.developers
```

## Analysis Details

| Analysis | File | Methods |
|---|---|---|
| Descriptive comparisons | `run_compare_chatbots.py` | Group sizes, profiles, adoption funnel, multi-homing, use cases (and the correlation of their shares between chatbots), effects, homing reasons, and coding at work outside computer occupations, by most-used chatbot, without covariates; chi-square, or Fisher–Freeman–Halton by Monte Carlo when an expected count is below 5, for shares and Kruskal–Wallis for means across the three chatbots; BH within each table |
| Chatbot tests | `run_compare_chatbots.py` | Logit (robust SEs, odds ratios) for binary outcomes and OLS (HC3) for continuous ones, with the main specification's other-chatbot indicator (Grok, Meta AI and other pooled: too few users to compare; the adoption funnel still shows Grok and Meta AI); separated levels set aside by the shared rule (`utils/stats.py`); joint Wald test of Gemini and Claude vs. ChatGPT, and with the other-chatbot indicator added as a robustness check; BH within each outcome family (usage, users, use cases, benefits); users model is a multinomial logit of ChatGPT, Gemini and Claude with a computer-occupation control; minimum detectable benefits-index difference at 80% power |
| Variance explained | `run_compare_chatbots.py` | R² of each usage measure on the chatbot alone (also without Claude users) and on demographics alone; Shapley–Owen split of each benefit outcome's R² over chatbot, demographic, usage and use-case blocks |
| Benefit gaps across chatbots | `run_compare_chatbots.py` | Chatbot gaps in benefits as controls are added in succession; benefits regressions with the chatbot test; subgroup means of the index, with each grouping's range |
| Open-ended themes | `themes.py`, `run_compare_chatbots.py` | Keyword rules, written on random samples of answers and not validated against human coding; theme shares by chatbot with the test across the three chatbots (BH within each field); theme outcomes in the use-case tests, with the computer-occupation control |
