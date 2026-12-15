# Lapsed Users

Compares lapsed users (no chatbot use in the last 90 days) with current users: who lapses,
their benefits and harms, the breadth of their use, and their views of chatbots.

## File Structure

```
aibenefits/analysis/lapsed_users/
├── README.md
├── data.py                     variables shared by the analyses
├── run_who_lapses.py           who lapses; predictors of lapsing
├── run_benefits_harms.py       benefits and harms; whether narrower use explains them
├── run_breadth.py              breadth of use
├── run_sentiment.py            views of chatbots
├── run_consistent_lapsed.py    robustness: consistent lapsed vs. all lapsed
└── run_group_comparisons.py    shares by user group, for the figures
```

## Usage

```bash
uv sync

# Whole section: builds the samples if needed, then runs every step below
scripts/lapsed_users.sh

# Who lapses, predictors of lapsing (default --descriptive-sample: core_sample_with_lapsed.csv, --sample: lapsed_sample.csv)
uv run python -m aibenefits.analysis.lapsed_users.run_who_lapses [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Benefits and harms (default --descriptive-sample: core_sample_with_lapsed.csv, --sample: lapsed_sample.csv)
uv run python -m aibenefits.analysis.lapsed_users.run_benefits_harms [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Breadth of use (default --descriptive-sample: core_sample_with_lapsed.csv, --sample: lapsed_sample.csv)
uv run python -m aibenefits.analysis.lapsed_users.run_breadth [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Views of chatbots (default --descriptive-sample: core_sample_with_lapsed.csv, --sample: lapsed_sample.csv)
uv run python -m aibenefits.analysis.lapsed_users.run_sentiment [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Consistent lapsed vs. all lapsed (default --descriptive-sample: core_sample_with_lapsed.csv, --sample: lapsed_sample.csv)
uv run python -m aibenefits.analysis.lapsed_users.run_consistent_lapsed [--descriptive-sample PATH] [--sample PATH] [--out-dir DIR]

# Shares by user group (default --descriptive-sample: core_sample_with_lapsed.csv)
uv run python -m aibenefits.analysis.lapsed_users.run_group_comparisons [--descriptive-sample PATH] [--out-dir DIR]

# Figures from results/ -> outputs/figures/
uv run python -m aibenefits.report.figures.lapsed_users [STEM ...]

# Tables from results/ -> outputs/latex_tables/lapsed_users/
uv run python -m aibenefits.report.latex_tables.lapsed_users [STEM ...]

# Macros for the numbers in the manuscript, from results/ -> outputs/latex_macros/lapsed_users/
uv run python -m aibenefits.report.latex_macros.lapsed_users
```

## Analysis Details

| Analysis | File | Methods |
|---|---|---|
| Who lapses | `run_who_lapses.py` | Logit of lapsing on the demographic controls (adjusted odds ratios, 95% CIs); joint Wald test per multi-level predictor, BH across predictors; predictors of lapsing: logit adding occupation, most-used chatbot, tenure, chatbots tried, who pays and work use, as average marginal effects in percentage points |
| Benefits and harms | `run_benefits_harms.py` | For each benefit and harm: Fisher's exact test; Model 1 adds the demographic controls; Model 2 adds breadth of use (domains, chatbots tried, work use) to test whether narrower use explains the gap; BH within the question (Model 2: within the benefits); counts by Mann–Whitney and OLS (HC3); sparse items flagged, separated control levels set aside by the shared rule (`utils/stats.py`) |
| Breadth of use | `run_breadth.py` | Chatbots tried, domains used, work use and tenure: Fisher's exact or Mann–Whitney, BH within the question, then logit (robust SEs) or OLS (HC3) with the demographic controls; who-lapses model with prior experience added; lapsed vs. light current users |
| Sentiment | `run_sentiment.py` | Current and expected views: Fisher's exact and Mann–Whitney on the 5-point scale; Model 1 adds demographics, Model 2 breadth and number of benefits; BH within each test |
| Consistent-lapsed robustness | `run_consistent_lapsed.py` | Re-runs who lapses, benefits and harms, breadth and sentiment with consistent lapsed users in place of all lapsed; flags changes in significance, direction or magnitude, and estimability |
| Group comparisons | `run_group_comparisons.py` | Current, light current (weekly or less), lapsed and all users: profile, benefits, negative effects and chatbots tried by group; Fisher's exact (Mann–Whitney for chatbots tried) of lapsed vs. current and vs. light current users, BH within each family |
