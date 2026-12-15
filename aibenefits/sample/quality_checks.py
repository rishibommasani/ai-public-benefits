"""Stage 2: quality checks, at the respondent and at the answer level.

The same rules serve two purposes:

- Respondent level (the models). Each check returns True for each respondent who should
  be dropped. Every check runs on every respondent and is stored as a flag, so each
  analytic sample is a combination of flags (see SAMPLES in build_samples.py).
- Answer level (the descriptive statistics). add_validity() marks each answer that is
  usable, so a statistic sets only the failing answer to missing and keeps every
  respondent whose answer to *its* question passes. It adds these boolean columns:

    positive_effects_valid       POSITIVE_EFFECTS_SELECT_ALL answered, and "None of
                                 these" not ticked with another effect
    negative_effects_valid       the same for NEGATIVE_EFFECTS_SELECT_ALL
    substitutes_valid_<domain>   the domain is used, PERSONAL_<DOMAIN>_SUBSTITUTES is
                                 answered, and "did not do this before" is not ticked
                                 with another substitute (one per DOMAINS entry,
                                 lowercased)

  Usefulness needs no flag, because a blank rating is already missing.

Both levels are built from the answer-level rules (exclusive_conflict, a blank
answer, _uses_domain), so they flag the same respondents by construction.
"""

import pandas as pd

from aibenefits.sample.codebook import (
    COVARIATES,
    DID_NOT_DO_THIS_BEFORE,
    DOMAINS,
    NEGATIVE_NONE_OF_THESE,
    POSITIVE_NONE_OF_THESE,
    selected,
)

EFFECTS_VALIDITY = {  # validity column: (answer column, its "None of these" option)
    "positive_effects_valid": ("POSITIVE_EFFECTS_SELECT_ALL", POSITIVE_NONE_OF_THESE),
    "negative_effects_valid": ("NEGATIVE_EFFECTS_SELECT_ALL", NEGATIVE_NONE_OF_THESE),
}
SUBSTITUTES_VALIDITY = {  # validity column: (domain number, answer column)
    f"substitutes_valid_{domain.lower()}": (number, f"PERSONAL_{domain}_SUBSTITUTES")
    for number, domain in enumerate(DOMAINS, start=1)
}


# ----------------------------------------------------------------- answer-level rules
def _options(df, column):
    """The options ticked in each answer of a column.

    Args:
        df: Respondents, answers as text.
        column: A CODEBOOK column.

    Returns:
        A Series on df's index of sets of option numbers (empty for a blank answer).
    """
    return df[column].map(lambda answer: selected(answer, column))


def _uses_domain(df):
    """Whether each respondent uses each personal-use domain.

    Args:
        df: Respondents, answers as text.

    Returns:
        {domain number (1 to 10): boolean Series on df's index}; the position in
        DOMAINS is number - 1.
    """
    uses = _options(df, "PERSONAL_USE_CASES")
    return {
        number: uses.map(lambda chosen, n=number: n in chosen)
        for number in range(1, len(DOMAINS) + 1)
    }


def exclusive_conflict(df, column, exclusive):
    """True where an answer ticks its exclusive option together with another option.

    Args:
        df: Respondents, answers as text.
        column: A select-all CODEBOOK column.
        exclusive: The option number that excludes the others ("None of these", "did
            not do this before").

    Returns:
        A boolean Series on df's index (False for a blank answer).
    """
    return _options(df, column).map(
        lambda chosen: exclusive in chosen and len(chosen) > 1
    )


def exclusive_option_valid(df, column, exclusive):
    """True where an answer is given and its exclusive option is not ticked with another.

    Args:
        df: Respondents, answers as text.
        column: A select-all CODEBOOK column.
        exclusive: The option number that excludes the others.

    Returns:
        A boolean Series on df's index.
    """
    return df[column].notna() & ~exclusive_conflict(df, column, exclusive)


def _any(series):
    """Element-wise OR of boolean Series on one index.

    Args:
        series: An iterable of boolean Series sharing one index.

    Returns:
        A boolean Series, True where any input is True.
    """
    out = None
    for s in series:
        out = s if out is None else out | s
    return out


# ----------------------------------------------------------------- respondent checks
def ticked_none_with_other_effects(df):
    """True if the respondent ticked 'None of these' with another effect.

    Args:
        df: Respondents, answers as text.

    Returns:
        A boolean Series on df's index (either effects question counts).
    """
    return _any(
        exclusive_conflict(df, column, none_of_these)
        for column, none_of_these in EFFECTS_VALIDITY.values()
    )


def ticked_new_activity_with_other_substitutes(df):
    """True if the respondent ticked 'did not do this before' with another substitute.

    Only the domains the respondent uses count.

    Args:
        df: Respondents, answers as text.

    Returns:
        A boolean Series on df's index.
    """
    used = _uses_domain(df)
    return _any(
        used[number] & exclusive_conflict(df, column, DID_NOT_DO_THIS_BEFORE)
        for number, column in SUBSTITUTES_VALIDITY.values()
    )


def left_effects_blank(df):
    """True if the respondent left either effects question blank.

    Args:
        df: Respondents, answers as text.

    Returns:
        A boolean Series on df's index.
    """
    return _any(df[column].isna() for column, _ in EFFECTS_VALIDITY.values())


def uses_no_personal_domain(df):
    """True if the respondent uses a chatbot for no personal-use domain.

    Args:
        df: Respondents, answers as text.

    Returns:
        A boolean Series on df's index.
    """
    return ~_any(_uses_domain(df).values())


def left_usefulness_blank(df):
    """True if the respondent left a usefulness rating blank for a domain they use.

    Args:
        df: Respondents, answers as text.

    Returns:
        A boolean Series on df's index.
    """
    used = _uses_domain(df)
    return _any(
        used[number] & df[f"PERSONAL_{domain}_USEFULNESS"].isna()
        for number, domain in enumerate(DOMAINS, start=1)
    )


def left_substitutes_blank(df):
    """True if the respondent left a substitution question blank for a domain they use.

    Args:
        df: Respondents, answers as text.

    Returns:
        A boolean Series on df's index.
    """
    used = _uses_domain(df)
    return _any(
        used[number] & df[column].isna()
        for number, column in SUBSTITUTES_VALIDITY.values()
    )


def missing_a_covariate(df):
    """True if the respondent is missing any of the COVARIATES.

    Args:
        df: Respondents, answers as text.

    Returns:
        A boolean Series on df's index.
    """
    return df[COVARIATES].isna().any(axis=1)


# (flag column, description, check), in the order the team applies them. The flow
# table counts each step among respondents who passed the earlier steps.
QUALITY_CHECKS = [
    (
        "drop_none_with_effects",
        "ticked 'None of these' with another effect",
        ticked_none_with_other_effects,
    ),
    (
        "drop_new_activity_with_substitutes",
        "ticked 'did not do this before' with another substitute",
        ticked_new_activity_with_other_substitutes,
    ),
    ("drop_effects_blank", "left the effects questions blank", left_effects_blank),
    ("drop_no_personal_domain", "uses no personal-use domain", uses_no_personal_domain),
    ("drop_usefulness_blank", "left a usefulness rating blank", left_usefulness_blank),
    (
        "drop_substitutes_blank",
        "left a substitution question blank",
        left_substitutes_blank,
    ),
]
COVARIATE_CHECK = ("drop_missing_covariate", "missing a covariate", missing_a_covariate)
ALL_CHECKS = [*QUALITY_CHECKS, COVARIATE_CHECK]


def flag_checks(df):
    """Run every check on every respondent.

    Args:
        df: Respondents, answers as text.

    Returns:
        A DataFrame with one boolean column per check (see ALL_CHECKS), on df's index.
    """
    return pd.DataFrame(
        {flag: check(df).astype(bool) for flag, _, check in ALL_CHECKS},
        index=df.index,
    )


# ----------------------------------------------------------------- answer validity
def add_validity(df):
    """Add the validity columns (the keys of EFFECTS_VALIDITY and SUBSTITUTES_VALIDITY).

    Args:
        df: Respondents, answers as text.

    Returns:
        A copy of df with the validity columns (bool) added.
    """
    used = _uses_domain(df)
    out = {}
    for name, (column, none_of_these) in EFFECTS_VALIDITY.items():
        out[name] = exclusive_option_valid(df, column, none_of_these)
    for name, (number, column) in SUBSTITUTES_VALIDITY.items():
        out[name] = used[number] & exclusive_option_valid(
            df, column, DID_NOT_DO_THIS_BEFORE
        )
    return df.assign(**out)
