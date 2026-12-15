"""The composite_index analysis variables.

recode() adds the analysis variables to a sample (core_sample.csv for the descriptive
statistics, regression_sample.csv for the models). The coding
is the main specification's (utils/recode.py), whose regressors (MAIN_SPECIFICATION) are
this section's. Effects and substitutes are missing where that answer is not valid
(utils/recode.py), which never happens in the regression sample. run_index_weights.py and
run_gdpb_validation.py take the index apart into its elements (index_elements). The
external inputs (GDP-B, LifeVal, the reweighting benchmarks) are in external_data.py.
"""

from aibenefits.analysis.utils.recode import (
    BENEFIT_INDICATORS,
    CHATBOT_FIXED_EFFECTS,
    DEMOGRAPHICS,
    DOMAIN_INDICATORS,
    DOMAIN_KEYS,
    DOMAIN_LABELS,
    HARM_INDICATORS,
    USAGE,
    add_columns,
    chatbot_flags,
    demographics,
    domain_flags,
    effect_flags,
    main_spec_indicators,
    usage,
)

# ----------------------------------------------------------------- groupings
# The index's elements are the 8 positive and 11 negative effects (BENEFIT_INDICATORS and
# HARM_INDICATORS, utils/recode.py) and each domain's part of U (index_elements)
B2_PARTS = [f"b2_{key}" for key in DOMAIN_KEYS.values()]
# The effects' short labels, in the results CSVs and the GDP-B script's output, {column: label}
EFFECT_LABELS = {
    "benefit_curious": "More curious, willing to explore new topics",
    "benefit_confidence": "Confidence to attempt new things",
    "benefit_less_isolated": "Less isolated or more supported",
    "benefit_communicate": "Better able to communicate or express ideas",
    "benefit_more_control": "More in control of my life or decisions",
    "benefit_saved_time": "Saved me time",
    "benefit_saved_money": "Saved me money",
    "benefit_less_anxiety": "Less anxiety or stress about a problem",
    "harm_incorrect_info": "Received incorrect information",
    "harm_regret": "Made a decision I regretted",
    "harm_less_capable": "Less capable at tasks I used to do",
    "harm_losing_skills": "Losing skills I previously had",
    "harm_too_much_time": "Spent more time than intended",
    "harm_data_privacy": "Uncomfortable about my data",
    "harm_biased": "Biased, offensive, or tone-deaf responses",
    "harm_dependent": "Emotionally dependent on it",
    "harm_pushed": "Pushed toward a product, service, or view",
    "harm_felt_worse": "Felt worse about myself",
    "harm_stigma": "Negative stigma from others",
}
# How respondents did an activity before chatbots, in the order of the tables and figures:
# {substitute key (utils.recode.SUBSTITUTE_KEYS): label}
SUBSTITUTE_LABELS = {
    "professional": "A professional",
    "paid_product": "A paid product or service",
    "unpaid_help": "Unpaid help",
    "free_resources": "Free resources",
    "own_effort": "Own effort",
    "new_activity": "New activity",
}
# Weekly time spent on chatbots, in six bands (0 = less than 15 minutes is the reference)
WEEKLY_TIME_LABELS = [
    "Less than 15 minutes",
    "15--30 minutes",
    "30 minutes--1 hour",
    "1--3 hours",
    "3--5 hours",
    "5 hours or more",
]
# The five indexes of run_index_weights.py, {name: label}, in the printed output and the tables
INDEX_NAMES = {
    "baseline": "Benefits index (baseline)",
    "equal_z": "Equal z-scores",
    "inverse_covariance": "Inverse covariance",
    "equal_thirds": "Equal thirds",
    "lifeval": "LifeVal category weights",
}
# Every element of the index (index_elements columns), {column: label}
ITEM_LABELS = {
    **EFFECT_LABELS,
    **{f"b2_{key}": DOMAIN_LABELS[key] for key in DOMAIN_KEYS.values()},
    "b1": r"Positive effects ($P_i$)",
    "b2": r"Usefulness ($U_i$)",
    "h": r"Negative effects ($N_i$)",
}

# The household activity categories' block, in the tables and the Shapley decomposition
DOMAIN_BLOCK = "Household activity categories"
# The blocks of the Shapley-Owen decomposition of R^2, in the order the columns add them
SHAPLEY_GROUPS = {
    "Demographics": DEMOGRAPHICS,
    "Chatbot fixed effects": CHATBOT_FIXED_EFFECTS,
    "Usage characteristics": USAGE,
    DOMAIN_BLOCK: DOMAIN_INDICATORS,
}


# ----------------------------------------------------------------- recode
def recode(df):
    """Add the analysis variables: the regressors of the main specification and the effects.

    Args:
        df: Respondents, answers as text.

    Returns:
        A copy of df with the analysis variables added; MAIN_SPECIFICATION selects the
        regressors. A blank answer is NaN (utils/recode.py); the regression sample has no
        blank covariates.
    """
    out = {}
    out.update(demographics(df))
    out.update(chatbot_flags(df))
    out.update(usage(df))
    out.update(main_spec_indicators(out))
    out.update(domain_flags(df, substitutes=True))
    out.update(effect_flags(df))
    return add_columns(df, out)


# ----------------------------------------------------------------- helpers
def index_elements(df):
    """The benefits index and its elements, from the recoded effects and domains.

    All on a 0-1 scale: P (column b1) = share of the 8 positive effects, N (column h) = share
    of the 11 negative effects, U (column b2) = mean usefulness (0-4) over the domains rated,
    divided by 4, as in sample/build_samples.py (NaN if none is rated). In core_sample.csv and
    regression_sample.csv the columns b1, b2 and h are instead the count of positive effects
    (0-8), the mean usefulness (0-4) and the count of negative effects (0-11). Domain d's part
    of U is u_d / (4 n_rated) if d is rated and 0 otherwise, so the 10 parts add up to U.

    Args:
        df: A recoded sample (recode()).

    Returns:
        A DataFrame on df's index: BENEFIT_INDICATORS and HARM_INDICATORS (1.0/0.0), B2_PARTS, b1,
        b2, h and the index, cbi = 1/2 (P + U) - N.
    """
    out = df[BENEFIT_INDICATORS + HARM_INDICATORS].copy()
    n_rated = sum(df[f"useful_{key}"].notna() for key in DOMAIN_KEYS.values())
    for key in DOMAIN_KEYS.values():
        out[f"b2_{key}"] = (df[f"useful_{key}"] / (4 * n_rated)).fillna(
            0.0
        )  # 0 if not rated
    out["b1"] = out[BENEFIT_INDICATORS].mean(axis=1, skipna=False)
    out["b2"] = out[B2_PARTS].sum(axis=1).where(n_rated > 0)
    out["h"] = out[HARM_INDICATORS].mean(axis=1, skipna=False)
    out["cbi"] = 0.5 * (out["b1"] + out["b2"]) - out["h"]
    return out
