"""The adoption_benefits analysis variables.

recode() adds the analysis variables to core_sample.csv (all 1,853 current users,
unweighted): the household activities used and how useful each is (the main
specification's coding, utils/recode.py), and whether an activity is used and rated very
or extremely useful.
"""

from aibenefits.analysis.utils.recode import (
    DOMAIN_INDICATORS,
    DOMAIN_KEYS,
    add_columns,
    domain_flags,
)

# ----------------------------------------------------------------- groupings
# Usefulness 3 or 4 on the 0 ("Not useful") to 4 ("Extremely useful") scale
VERY_USEFUL = 3
# {domain key: option number of PERSONAL_USE_CASES}
DOMAIN_NUMBER = {key: number for number, key in DOMAIN_KEYS.items()}
# The activities' very-useful columns, in the survey's order (DOMAIN_KEYS)
VERY_USEFUL_COLS = [f"very_useful_{key}" for key in DOMAIN_KEYS.values()]


# ----------------------------------------------------------------- recode
def recode(df):
    """Add the analysis variables.

    Args:
        df: Respondents, answers as text.

    Returns:
        A copy of df with the analysis variables added.
    """
    out = {}
    out.update(domain_flags(df))
    # activity used and rated very or extremely useful (1.0/0.0): 0 for a non-user (the
    # skip implies it), NaN for a user who left the rating blank
    for key in DOMAIN_KEYS.values():
        useful = out[f"useful_{key}"]
        out[f"very_useful_{key}"] = (
            (useful >= VERY_USEFUL)
            .astype(float)
            .where(useful.notna() | (out[f"use_{key}"] == 0))
        )
    return add_columns(df, out)


# ----------------------------------------------------------------- helpers
def activity_order(df):
    """The domain keys from the most to the least used (ties in survey order).

    Args:
        df: A recoded sample.

    Returns:
        A list of DOMAIN_KEYS values.
    """
    shares = df[DOMAIN_INDICATORS].mean().sort_values(ascending=False, kind="stable")
    return [column.removeprefix("use_") for column in shares.index]
