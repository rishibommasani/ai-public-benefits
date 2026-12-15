"""The census_comparison analysis variables.

recode() adds the analysis variables that both run files use to core_sample.csv: the
main specification's demographic, chatbot and usage blocks (utils/recode.py) and
adult_25_plus. Each run file adds its own variables: run_marginals.py the survey's own
answer categories for the Census comparison, run_text_statistics.py the indicators the
descriptives text quotes. Shares keep every respondent in N, the one exception to the
shared rule (utils/recode.py), with a blank or a refusal as its own nonresponse row. The
Census benchmarks, and the survey categories they are compared with, are in
external_data.py.
"""

from aibenefits.analysis.utils.recode import (
    add_columns,
    chatbot_flags,
    demographics,
    option_number,
    usage,
)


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
    # aged 25 or older (AGE options 25 - 34 to 85 or older), 0 if blank: the ACS reports
    # detailed education for 25+ only
    out["adult_25_plus"] = option_number(df, "AGE").isin(range(2, 9)).astype(float)
    return add_columns(df, out)
