# Survey vs. Census Marginals

Compares the demographics of current users with US Census marginals for age, gender, race
and education, and computes the numbers quoted in the manuscript's descriptives.

## File Structure

```
aibenefits/analysis/census_comparison/
├── README.md
├── data.py                    variables shared by the analyses
├── external_data.py           ACS benchmarks and category mappings
├── run_marginals.py           survey vs. ACS marginals; sensitivity checks
└── run_text_statistics.py     numbers quoted in the manuscript's descriptives
```

## Usage

```bash
uv sync

# Whole section: builds the samples if needed, then runs every step below
scripts/census_comparison.sh

# Survey vs. ACS marginals, sensitivity checks (default --sample: core_sample.csv)
uv run python -m aibenefits.analysis.census_comparison.run_marginals [--sample PATH] [--out-dir DIR] \
    [--census-dir DIR] [--age-sex FILE] [--education FILE]

# Numbers quoted in the manuscript's descriptives (default --sample: core_sample.csv)
uv run python -m aibenefits.analysis.census_comparison.run_text_statistics [--sample PATH] [--out-dir DIR]

# Tables from results/ -> outputs/latex_tables/census_comparison/
uv run python -m aibenefits.report.latex_tables.census_comparison [STEM ...]

# Macros for the numbers in the manuscript, from results/ -> outputs/latex_macros/census_comparison/
uv run python -m aibenefits.report.latex_macros.census_comparison
```

## Analysis Details

| Analysis | File | Methods |
|---|---|---|
| Census marginals | `run_marginals.py` | Unweighted shares in the survey's own categories, mapped to ACS 2024 rows (S0101 age and sex, adults 18+; S1501 education and race, adults 25+, so education uses respondents 25+); race by the Census rule (two or more boxes → two or more races); blanks and refusals kept as a nonresponse row so each block sums to 100%; difference = survey − US, in percentage points |
| Sensitivity checks | `run_marginals.py` | Education of all respondents (including 18–24) vs. ACS adults 25+, and vs. ACS adults 18+ in four coarse categories |
| Descriptives text statistics | `run_text_statistics.py` | Unweighted shares of all respondents unless stated |
