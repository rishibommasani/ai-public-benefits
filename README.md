# Public Benefits of Frontier AI

This repository contains the data collected in November 2026 and code to replicate the *Public Benefits of Frontier AI* (Bommasani et al., 2026).
The codebase runs every analysis in the paper. The outputs include the diagrams, figures, tables, and in-text numbers in the paper.

## Overview of study

The paper is based around a new survey that is designed and fielded to a nationally representative sample of US adult chatbot users in November 2026 on Prolific.
The goal of the study is to understand the public benefits attributed to frontier AI.
For more details on the study, visit [aibenefits.stanford.edu](https://aibenefits.stanford.edu).

## Data

- `data/public/nov_2026/survey_responses_public.csv`: De-identified survey data (2,166 responses total)
- `data/public/nov_2026/survey_responses_public_post_processing_report.pdf`: How the public data file was produced from the raw responses
- `data/public/other_evidence/other_evidence_sources.csv`: Other published evidence on the benefits of frontier AI
- `survey_instruments/nov_2026/questionnaire.pdf`: The November 2026 questionnaire
- `data/external/`: ACS 2024 1-year tables S0101 (age and sex) and S1501
  (educational attainment), used for the survey-vs-census comparison.
- Not included: the GDP-B export and its crosswalk, which are private. They are used only
  for the GDP-B comparison in the composite index appendix, which `scripts/run_all.sh`
  skips without them (see `aibenefits/analysis/composite_index/README.md`).

## Requirements

- Python 3.11, pinned in `.python-version`, which `uv sync` uses (it downloads 3.11 if needed).
  The pinned dependencies do not build on Python 3.14.
- [uv](https://docs.astral.sh/uv/)

## Usage

To run everything:

```bash
uv sync
scripts/run_all.sh            # build the analytic samples, then run every analysis
```

or one step at a time:

```bash
uv sync
scripts/build_samples.sh      # build the analytic samples
scripts/<section>.sh          # run one section's analyses and write its figures, tables and macros
scripts/report.sh             # rewrite every figure, table and macro from existing results
```

The `<section>` scripts are `census_comparison`, `adoption_benefits`, `composite_index`,
`developers`, `mental_health`, `public_opinion` and `lapsed_users`, which match the main sections of the paper.

## Repository layout

```
├── pyproject.toml, uv.lock   pinned dependencies
├── scripts/                  bash entry points: build the samples, run each analysis section, rebuild the report
├── survey_instruments/nov_2026/  questionnaire.pdf
├── data/
│   ├── public/nov_2026/      survey_responses_public.csv, the input of every analysis, and its post-processing report
│   ├── public/other_evidence/  other_evidence_sources.csv
│   ├── external/             ACS 2024 tables
│   └── processed/nov_2026/   analytic samples, written by scripts/build_samples.sh (not included)
├── outputs/                  written by the scripts (not included)
│   ├── results/<section>/    results CSVs, plus .txt and .md summaries
│   ├── latex_tables/<section>/
│   ├── latex_macros/         <section>/numbers.tex, plus numbers.tex, which inputs them all
│   └── figures/              every figure, as .pdf and .png
└── aibenefits/
    ├── config.py             paths
    ├── sample/               analytic sample construction
    ├── analysis/<section>/   each section's variables (data.py) and analyses (run_*.py)
    ├── analysis/utils/       shared helpers: recode.py (answers -> variables), stats.py (models and tests),
    │                         results.py (results tables and quoted numbers)
    └── report/               figures/, latex_tables/ and latex_macros/, which read the results CSVs;
                              utils/ holds the figure theme, labels and LaTeX formatting
```

Each analysis section includes a README that describes its files, usage and methods.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The bundled
Figtree fonts (`aibenefits/report/utils/fonts/`) are under the SIL Open Font License
(see `OFL.txt` in that folder).


## How to cite

If you use this code or data, please cite the paper:

> Rishi Bommasani, Maggie Wang, Francesco Spizzuoco, Zak Rogoff, Rhea Bergman, Vaishnavi Kumbala, Victor Y. Wu, Tina Behzad, Ned Cooper, David Nguyen, and Avinash Collis. 2026. Public Benefits of Frontier AI.

```bibtex
@misc{bommasani2026publicbenefits,
  title  = {Public Benefits of Frontier {AI}},
  author = {Bommasani, Rishi and Wang, Maggie and Spizzuoco, Francesco and Rogoff, Zak and Bergman, Rhea and Kumbala, Vaishnavi and Wu, Victor Y. and Behzad, Tina and Cooper, Ned and Nguyen, David and Collis, Avinash},
  year   = {2026}
}
```

When you use the survey data, also name the file and wave, for example: AI Benefits Index survey, November 2026 wave, `data/public/nov_2026/survey_responses_public.csv`.
