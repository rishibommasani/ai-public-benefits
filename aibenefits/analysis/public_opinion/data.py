"""The public_opinion analysis variables.

recode() adds the analysis variables to core_sample.csv (the overall-opinion analysis,
1,853 current users) or regression_sample.csv (the predictors analysis, 1,707), with the
main specification's coding (utils/recode.py). Each run file adds its own variables:
run_overall_opinion.py the ratings' labels, run_opinion_predictors.py usage frequency and
weekly time as linear scores (freq_score, time_score).
"""

from aibenefits.analysis.utils.recode import (
    LEVELS,
    add_columns,
    chatbot_flags,
    demographics,
    domain_flags,
    main_spec_indicators,
    sentiment,
    usage,
)

# ----------------------------------------------------------------- groupings
# Usage frequency as a score, 1 = about once a week or less ... 4 = multiple times a day
FREQ_SCORE = {
    level: score for score, level in enumerate(LEVELS["frequency"][1], start=1)
}


# ----------------------------------------------------------------- recode
def recode(df):
    """Add the analysis variables.

    Args:
        df: Respondents, answers as text.

    Returns:
        A copy of df with the analysis variables added.
    """
    out = {}
    out.update(demographics(df))
    out.update(chatbot_flags(df))
    out.update(usage(df))
    out.update(main_spec_indicators(out))
    out.update(domain_flags(df))
    out.update(sentiment(df))
    return add_columns(df, out)
