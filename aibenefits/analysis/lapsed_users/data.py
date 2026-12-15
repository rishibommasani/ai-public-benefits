"""The lapsed_users analysis variables.

recode() adds the analysis variables to a sample. The coding is the main
specification's (utils/recode.py); the demographic controls are DEMOGRAPHICS, with the
references 18-34, female, under $50k, below bachelor's, White, not Hispanic, Democrat,
English only.

Two samples, each read directly. The descriptive statistics (counts, shares, means,
distributions and unadjusted tests) use core_sample_with_lapsed.csv (current and lapsed
users), where an invalid effects answer is missing rather than the respondent dropped. The
models (adjusted logit and OLS) use lapsed_sample.csv, its respondents who also pass the
quality checks.

Conventions shared by the analyses: logistic regression with robust (sandwich) SEs and
OLS with HC3 SEs (the shared rule, utils/stats.py); adjusted odds ratios with 95% CIs;
Benjamini-Hochberg FDR at 5% within each analysis family; complete-case analysis
(complete_case).
"""

from aibenefits.analysis.utils.recode import (
    BENEFIT_KEYS,
    DEMOGRAPHICS,
    HARM_KEYS,
    add_columns,
    chatbot_flags,
    demographics,
    domain_flags,
    effect_flags,
    is_option,
    main_spec_indicators,
    sentiment,
    usage,
)

# ----------------------------------------------------------------- groupings
# The benefits and harms, in the order of the tables and figures (option numbers)
BENEFIT_COLS = [f"benefit_{BENEFIT_KEYS[n]}" for n in [6, 7, 8, 3, 1, 5, 4, 2]]
HARM_COLS = [f"harm_{HARM_KEYS[n]}" for n in [1, 8, 5, 4, 2, 10, 6, 12, 9, 7, 3]]


# ----------------------------------------------------------------- recode
def recode(df):
    """Add the analysis variables.

    Args:
        df: Respondents, answers as text, with lapsed_user.

    Returns:
        A copy of df with the analysis variables added.
    """
    out = {}
    out.update(demographics(df))
    out.update(chatbot_flags(df))
    out.update(usage(df))
    out.update(main_spec_indicators(out))
    out.update(domain_flags(df))
    out.update(effect_flags(df))
    out.update(sentiment(df))
    out["lapsed"] = df["lapsed_user"].astype(float)
    # a lapsed user is not a light current user
    light_use = (
        out["frequency"]
        .eq("About once a week or less")
        .astype(float)
        .where(out["frequency"].notna())
    )
    out["light_current"] = light_use.where(out["lapsed"] == 0, 0.0)
    # the profile's demographics (raw descriptives only) with no main-specification dummy:
    # two reference levels and a pooled one (Republican and $100k+ are party=Republican and
    # income=100k+); a refusal is an answer, not the trait ("Prefer not to say" is not
    # female, utils/recode.py)
    out["female"] = is_option(df, "GENDER", [2])
    out["age_18_34"] = out["age"].eq("18-34").astype(float).where(out["age"].notna())
    out["ba_plus"] = (
        out["education"]
        .isin(["Bachelor's", "Graduate"])
        .astype(float)
        .where(out["education"].notna())
    )
    out["tenure_1y"] = is_option(
        df, "USE_DURATION", [4, 5]
    )  # 1-2 years, more than 2 years
    out["tried_3plus"] = (
        (out["n_tried"] >= 3).astype(float).where(out["n_tried"].notna())
    )
    out["tried_one"] = (out["n_tried"] == 1).astype(float).where(out["n_tried"].notna())
    out["domains_3plus"] = (
        (out["n_domains"] >= 3).astype(float).where(out["n_domains"].notna())
    )
    out["domains_none"] = (
        (out["n_domains"] == 0).astype(float).where(out["n_domains"].notna())
    )
    out["any_benefit"] = 1 - out["no_benefits"]
    return add_columns(df, out)


# ----------------------------------------------------------------- helpers
def complete_case(df, extra=()):
    """The rows with every demographic control and extra variable present.

    Args:
        df: A recoded sample.
        extra: Further columns that must be present.

    Returns:
        (the complete cases, the number of rows dropped).
    """
    cc = df.dropna(subset=[*DEMOGRAPHICS, *extra]).copy()
    return cc, len(df) - len(cc)
