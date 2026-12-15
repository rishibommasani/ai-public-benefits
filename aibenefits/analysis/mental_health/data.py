"""The mental_health analysis variables.

recode() adds the analysis variables to a sample: the core sample (the descriptive
statistics and unadjusted tests) or the regression sample (the logistic regressions),
each read directly. Answers that fail a validity check
(sample/quality_checks.py) are missing in the core sample. The coding is
the main specification's (utils/recode.py), whose chatbot fixed effects pool Meta AI and
Grok into Other; the categorical chatbot column is pooled the same way. The logit models
read the dummies (utils/recode.py dummies); the descriptive statistics read the
categorical covariates as pandas Categoricals (reference level first).
"""

import pandas as pd

from aibenefits.analysis.utils.recode import (
    BENEFIT_KEYS,
    HARM_KEYS,
    LEVELS,
    add_columns,
    chatbot_flags,
    demographics,
    domain_flags,
    effect_flags,
    main_spec_indicators,
    usage,
)

# ----------------------------------------------------------------- groupings
# The emotional and mental health (EMH) domain and effects (option numbers)
EMH_DOMAIN = "emotional_health"
EMH_USE_COL = f"use_{EMH_DOMAIN}"
EMH_BENEFIT_COLS = [
    f"benefit_{BENEFIT_KEYS[n]}" for n in [8, 3, 5]
]  # less anxiety, less isolated, more control
EMH_HARM_COLS = [f"harm_{HARM_KEYS[n]}" for n in [8, 10]]  # dependent, felt worse
EMH_COLS = EMH_BENEFIT_COLS + EMH_HARM_COLS


# ----------------------------------------------------------------- recode
def recode(df):
    """Add the analysis variables.

    Args:
        df: Respondents, answers as text.

    Returns:
        A copy of df with the analysis variables added. Substitute answers are
        sub_<option key>_<domain key>: 1.0 if ticked, 0.0 if not, NaN if the respondent
        does not use the domain.
    """
    out = {}
    out.update(demographics(df))
    out.update(chatbot_flags(df))
    out.update(usage(df))
    out.update(main_spec_indicators(out))
    out.update(domain_flags(df, substitutes=True))
    out.update(effect_flags(df))
    # the categorical covariates of the descriptive statistics, as Categoricals with the
    # levels in LEVELS order, so that the first is the reference
    for name in ["age", "gender", "income", "education", "race", "party", "frequency"]:
        out[name] = pd.Categorical(out[name], categories=list(LEVELS[name][1]))
    # Meta AI and Grok pooled into Other, as in the main specification's fixed effects
    chatbots = ["ChatGPT", "Claude", "Gemini", "Other"]
    out["chatbot"] = pd.Categorical(
        out["chatbot"].replace({"Meta AI": "Other", "Grok": "Other"}),
        categories=chatbots,
    )
    return add_columns(df, out)
