# Composite Index

Builds the Consumer AI Benefits Index and asks who benefits, what AI substitutes for, and
how usage intensity relates to benefits, with robustness checks on the index's weights and a
comparison with GDP-B.

## File Structure

```
aibenefits/analysis/composite_index/
├── README.md
├── data.py                    index elements, effects, substitutes, labels
├── external_data.py           GDP-B, LifeVal and reweighting inputs
├── models.py                  raking, weights grid, GDP-B weight recovery
├── run_cbi.py                 who benefits, substitution, usage intensity
├── run_index_weights.py       robustness of the index's weights
└── run_gdpb_validation.py     comparison with GDP-B
```

## Usage

```bash
uv sync

# Whole section: builds the samples if needed, then runs every step below (GDP-B steps only with both files)
GDPB_FILE=PATH CROSSWALK_FILE=PATH scripts/composite_index.sh

# Who benefits, substitution, usage intensity (default --descriptive-sample: core_sample.csv, --sample: regression_sample.csv)
uv run python -m aibenefits.analysis.composite_index.run_cbi [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Robustness of the index's weights (default --descriptive-sample: core_sample.csv, --sample: regression_sample.csv)
uv run python -m aibenefits.analysis.composite_index.run_index_weights [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Comparison with GDP-B (default --sample: regression_sample.csv)
uv run python -m aibenefits.analysis.composite_index.run_gdpb_validation --gdpb PATH --crosswalk PATH [--sample PATH] [--out-dir DIR]

# Figures from results/ -> outputs/figures/
uv run python -m aibenefits.report.figures.composite_index [STEM ...]

# Tables from results/ -> outputs/latex_tables/composite_index/
uv run python -m aibenefits.report.latex_tables.composite_index [STEM ...]

# Macros for the numbers in the manuscript, from results/ -> outputs/latex_macros/composite_index/
uv run python -m aibenefits.report.latex_macros.composite_index
```

## Analysis Details

| Analysis | File | Methods |
|---|---|---|
| Who benefits | `run_cbi.py` | Index B = ½ (P + U) − N: P the share of the 8 positive effects, U the mean usefulness (0–4, ÷ 4) over the activities used, N the share of the 11 negative effects; summary statistics and correlations; OLS (HC3) of the standardized index on demographics, usage and activities; Wald tests with BH q-values (user features, usage features and the nested F-tests each one family); classical nested F-tests; Shapley–Owen split of R² |
| Substitution | `run_cbi.py` | What AI replaces, by activity; share for whom AI replaced a professional or paid product; usefulness of new vs. substituted activities, also within respondent; benefits by what AI replaced, within breadth groups; OLS (HC3) of the standardized index on having a new activity, and on the share of activities in which AI replaced a market input or each alternative, under the main specification's controls |
| Usage intensity | `run_cbi.py` | Power users (1+ year of use, at least a few times a week, frequent work use): concentration curves and Gini coefficients; OLS of the index on weekly time (intensive margin) and the ten activities (extensive margin), with time × activity interactions and a joint test of all 50; these Wald tests as one BH family |
| Robustness of the index | `run_index_weights.py` | Effect shares raked to US chatbot users by usage frequency (Pew) and age (Pew × ACS 2024); main specification for five indexes (baseline, equal z-scores, inverse covariance, equal thirds, LifeVal activity weights); every weighting of z(P), z(U), −z(N) on a 1% grid; leave one item out: Spearman correlation of the index with the index without each of its 29 items |
| GDP-B | `run_gdpb_validation.py` | Merge with GDP-B on Prolific ID; GDP-B logit gives the valuation v = X′γ; each index element regressed on X; v regressed on the predicted elements by constrained and unconstrained LS (3 components, 29 items), weights rescaled to the index's SD; fit in sample and by 10-fold CV × 20 repeats; constrained weights applied to the full regression sample under the main specification |

## GDP-B Data

`run_gdpb_validation.py` needs two private files that are not in the repository. Pass them
with `--gdpb PATH` and `--crosswalk PATH`, or set `GDPB_FILE` and `CROSSWALK_FILE` for
`scripts/composite_index.sh`. Without them the script stops, and the section script skips
the GDP-B steps and their tables and macros. Never commit either file.

| File | What it is |
|---|---|
| GDP-B export (`crossover_nov2026_wta_demographics_usage.xlsx`) | GDP-B November 2026 export, sheet `data`, one row per respondent with `PROLIFIC_PID`; the columns read are listed in the script's docstring. Proprietary |
| `nov_2026/public_crosswalk.csv` | `PROLIFIC_PID` for each `respondent_id` of the November 2026 public file. Private, held by the team |
