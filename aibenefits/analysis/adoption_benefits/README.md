# Adoption and Benefits

Describes how current users use chatbots for household activities (time spent, which
activities, how many, how useful) and which positive and negative effects they report, and
scales the shares to US adult chatbot users.

## File Structure

```
aibenefits/analysis/adoption_benefits/
├── README.md
├── data.py                 activity use and usefulness variables
├── run_activity_use.py     time spent, activity adoption, breadth, usefulness
└── run_effects.py          positive and negative effects; national scale
```

## Usage

```bash
uv sync

# Whole section: builds the samples if needed, then runs every step below
scripts/adoption_benefits.sh

# Time spent, adoption, co-occurrence, breadth, usefulness (default --sample: core_sample.csv)
uv run python -m aibenefits.analysis.adoption_benefits.run_activity_use [--sample PATH] [--out-dir DIR]

# Positive and negative effects, national scale (default --sample: core_sample.csv)
uv run python -m aibenefits.analysis.adoption_benefits.run_effects [--sample PATH] [--out-dir DIR]

# Figures from results/ -> outputs/figures/
uv run python -m aibenefits.report.figures.adoption_benefits [STEM ...]

# Macros for the numbers in the manuscript, from results/ -> outputs/latex_macros/adoption_benefits/
uv run python -m aibenefits.report.latex_macros.adoption_benefits
```

## Analysis Details

| Analysis | File | Methods |
|---|---|---|
| Time spent | `run_activity_use.py` | Cross-tab of weekly time (eight bins) by frequency of use, with row percentages |
| Activity adoption | `run_activity_use.py` | Share using each of the ten household activities, with 95% Wilson intervals |
| Activity co-occurrence | `run_activity_use.py` | Joint share, lift and phi for each pair of activities |
| Breadth | `run_activity_use.py` | Distribution of the number of activities used (0–10), with 95% Wilson intervals; Spearman correlations of breadth with frequency and weekly time, and the partial rank correlation of breadth and time given frequency |
| Adoption and usefulness | `run_activity_use.py` | Each activity's adoption, and the share of its raters who find it very or extremely useful (3–4 on 0–4), with 95% Wilson intervals |
| Positive effects | `run_effects.py` | Share reporting each of the eight positive effects, with 95% Wilson intervals |
| Negative effects | `run_effects.py` | Share reporting each of the eleven negative effects, and at least one, with 95% Wilson intervals |
| National scale | `run_effects.py` | Unweighted shares and Wilson intervals scaled to US adult chatbot users (271.5M adults × 0.49 adoption), for each positive effect, at least one, and very or extremely useful for each activity and for at least one; a global lower bound at 1 billion users |
