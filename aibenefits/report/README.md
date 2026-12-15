# Report

Draws the figures in the style of the Stanford HAI AI Index Report 2026, and writes the LaTeX
tables and the macros for the numbers in the manuscript, all from the results CSVs in
`outputs/results/<section>/`.

## File Structure

```
aibenefits/report/
├── README.md
├── figures/                      figures -> outputs/figures/
│   ├── conceptual.py             activity taxonomy and survey structure diagrams
│   ├── headline.py               headline figure
│   ├── adoption_benefits.py      adoption, usefulness, effects, national scale
│   ├── composite_index.py        substitution, power users, weights triangle
│   ├── developers.py             funnel, profiles, use cases, benefits by chatbot
│   ├── mental_health.py          EMH predictors, substitutes, benefits and harms
│   ├── lapsed_users.py           lapsed vs. current users
│   └── public_opinion.py         impact ratings and their predictors
├── latex_tables/                 tables -> outputs/latex_tables/<section>/
│   ├── census_comparison.py      survey vs. Census marginals
│   ├── composite_index.py        index statistics, regressions, weights, GDP-B
│   ├── developers.py             characteristics and benefits by chatbot
│   ├── mental_health.py          predictors, substitutes, benefit-harm coupling
│   └── lapsed_users.py           all vs. consistent lapsed users
├── latex_macros/                 macros -> outputs/latex_macros/<section>/numbers.tex
│   ├── __main__.py               runs every section's macros
│   ├── samples.py                sample sizes and filtration
│   ├── adoption_benefits.py      adoption and benefits numbers
│   ├── census_comparison.py      descriptives and Census numbers
│   ├── composite_index.py        benefits index numbers
│   ├── developers.py             comparing-chatbots numbers
│   ├── mental_health.py          mental health numbers
│   ├── lapsed_users.py           lapsed users numbers
│   ├── public_opinion.py         public opinion numbers
│   └── check_manuscript.py       manuscript numbers vs. macro values
└── utils/
    ├── style.py                  HAI figure theme
    ├── labels.py                 shared names for categories, effects, covariates
    ├── io.py                     load results; save figures, tables and macros
    ├── latex.py                  table and macro formatting
    └── fonts/                    Figtree (SIL Open Font License)
```

## Usage

```bash
uv sync

# Every figure, table and macro, from the existing results
scripts/report.sh

# Conceptual diagrams (no data) -> outputs/figures/
uv run python -m aibenefits.report.figures.conceptual [STEM ...]

# Headline figure, from the adoption_benefits and composite_index results -> outputs/figures/
uv run python -m aibenefits.report.figures.headline [STEM ...]

# One section's figures, from results/ -> outputs/figures/
uv run python -m aibenefits.report.figures.<section> [STEM ...]

# One section's tables, from results/ -> outputs/latex_tables/<section>/
uv run python -m aibenefits.report.latex_tables.<section> [STEM ...]

# Every section's macros -> outputs/latex_macros/
uv run python -m aibenefits.report.latex_macros

# Manuscript numbers vs. macro values -> outputs/latex_macros/manuscript_check.txt
uv run python -m aibenefits.report.latex_macros.check_manuscript MANUSCRIPT [--skip FILE ...]
```
