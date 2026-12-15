"""The developers analysis variables.

recode() adds the analysis variables to a sample (core_sample.csv for the descriptive
statistics, regression_sample.csv for the models), so both are coded identically. Answers
that fail a validity check (sample/quality_checks.py) are missing. The coding is the main
specification's (utils/recode.py), except: the profile tables describe race by the first
race listed (first_listed_race), and weekly time and tenure also enter as ordinal scales
(weekly_time, dur_ord).
"""

import pandas as pd

from aibenefits.analysis.utils.recode import (
    CHATBOT_KEYS,
    LEVELS,
    MAIN_CHATBOTS,
    add_columns,
    chatbot_flags,
    demographics,
    domain_flags,
    effect_flags,
    has_option,
    is_option,
    main_spec_indicators,
    option_number,
    sentiment,
    ticked,
    usage,
)

# ----------------------------------------------------------------- groupings
# The chatbots compared one by one in this section (MAIN_CHATBOTS): Grok (29 users) and Meta
# AI (36) have too few users and enter the models pooled with Other (the main
# specification's chatbot fixed effects); the adoption funnel still shows them
DEV_MAIN = MAIN_CHATBOTS
# Every most-used chatbot level (LEVELS): the three main chatbots first, then Grok, Meta AI
# and Other
DEV_ALL = MAIN_CHATBOTS + ["Grok", "Meta AI", "Other"]
# The five named chatbots' short names (utils.recode.CHATBOT_KEYS), by level name, in
# DEV_ALL order
CHATBOT_KEY_BY_NAME = {
    name: CHATBOT_KEYS[n]
    for name in DEV_ALL
    for n in LEVELS["chatbot"][1][name]
    if n in CHATBOT_KEYS
}

# Midpoint hours per week of each USE_TIME_WEEK option
HOURS_MIDPOINT = {1: 0.125, 2: 0.375, 3: 0.75, 4: 2, 5: 4, 6: 7.5, 7: 15, 8: 25}

# Reasons for one chatbot (SINGLE_CHATBOT_REASON, asked if SINGLE_CHATBOT_DOMINANT is
# "No") or two (MULTIPLE_CHATBOT_REASON, asked if "Yes"): (column, option number)
SINGLE_REASONS = [
    ("r1_familiar", 10),
    ("r1_style", 5),
    ("r1_accurate", 3),
    ("r1_cheaper", 1),
    ("r1_noreason", 8),
    ("r1_reputation", 7),
    ("r1_emotions", 4),
    ("r1_trustdata", 6),
    ("r1_unique", 2),
    ("r1_work_req", 11),
]
MULTIPLE_REASONS = [
    ("r2_tasks", 1),
    ("r2_unsatisfied", 4),
    ("r2_verify", 5),
    ("r2_limits", 3),
    ("r2_workpersonal", 2),
    ("r2_noreason", 6),
]


# ----------------------------------------------------------------- recode
def recode(df):
    """Add the analysis variables.

    Args:
        df: Respondents, answers as text: a sample, with its open-text answers.

    Returns:
        A copy of df with the analysis variables added.
    """
    out = {}
    out.update(demographics(df))
    out.update(chatbot_flags(df))
    out.update(usage(df))
    out.update(main_spec_indicators(out))
    out.update(domain_flags(df, substitutes=True))
    out.update(effect_flags(df))
    out.update(sentiment(df))

    # the profile's shares with no main-specification dummy: reference levels (18-34,
    # Democrat) and pooled ones (the other levels are the dummies, e.g. age=55+)
    out["age_u35"] = out["age"].eq("18-34").astype(float).where(out["age"].notna())
    out["ba_plus"] = (
        out["education"]
        .isin(["Bachelor's", "Graduate"])
        .astype(float)
        .where(out["education"].notna())
    )
    out["less_than_hs"] = is_option(df, "EDUCATION", [1])  # less than high school
    race = ticked(df, "RACE").map(first_listed_race, na_action="ignore")
    out["black_first"] = race.eq("Black").astype(float).where(race.notna())
    out["democrat"] = (
        out["party"].eq("Democrat").astype(float).where(out["party"].notna())
    )

    answered = out["frequency"].notna()
    out["daily"] = (
        out["frequency"]
        .isin(["Multiple times a day", "About once a day"])
        .astype(float)
        .where(answered)
    )
    out["multi_daily"] = (
        out["frequency"].eq("Multiple times a day").astype(float).where(answered)
    )
    weekly = option_number(df, "USE_TIME_WEEK")
    out["weekly_time"] = (weekly - 1).clip(
        upper=5
    )  # 0 = under 15 minutes; 5+ hours pooled
    out["hours_wk"] = weekly.map(HOURS_MIDPOINT)
    out["h3plus"] = is_option(df, "USE_TIME_WEEK", [5, 6, 7, 8])  # 3 hours or more
    out["dur_ord"] = option_number(df, "USE_DURATION") - 1  # 0 = under 3 months
    out["tenure_2y"] = is_option(df, "USE_DURATION", [5])  # more than 2 years

    # everyone saw the occupation question, so non-workers are coded 0. A blank occupation
    # is NaN, except where work use settles the flag: computer_occ is 0 for a non-worker,
    # computer_not_working 0 for a worker.
    out["work_freq"] = is_option(df, "WORK_USE_MOST_USED", [1])  # yes, frequently
    working = 1 - is_option(
        df, "WORK_USE_MOST_USED", [4]
    )  # not "not currently working"
    out["personal_freq"] = is_option(
        df, "PERSONAL_USE_MOST_USED", [1]
    )  # yes, frequently
    is_computer = (
        df["OCCUPATION"]
        .eq("Computer Occupations")
        .astype(float)
        .where(df["OCCUPATION"].notna())
    )
    out["computer_occ"] = (is_computer * working).mask(working == 0, 0.0)
    out["computer_not_working"] = (is_computer * (1 - working)).mask(working == 1, 0.0)

    # paid and pays_personally are in usage; paid_access: anyone pays for the most-used
    # chatbot; employer_pays is NaN for an "Other" most-used chatbot, whose payer was not
    # asked
    payer = most_used_payer(df, out["chatbot"])
    is_other = out["chatbot"].eq("Other")
    paid_access = (
        payer.isin([1, 2, 3, 4]).astype(float).where(payer.notna())
    )  # the respondent, employer, family or other
    out["paid_access"] = paid_access.mask(is_other, out["pays_personally"])
    out["employer_pays"] = payer.eq(2).astype(float).where(payer.notna())  # an employer

    for column, items, asked_if in [  # SINGLE_CHATBOT_DOMINANT: 1 yes, 2 no
        ("SINGLE_CHATBOT_REASON", SINGLE_REASONS, 2),
        ("MULTIPLE_CHATBOT_REASON", MULTIPLE_REASONS, 1),
    ]:
        chosen = ticked(df, column)
        asked = is_option(df, "SINGLE_CHATBOT_DOMINANT", [asked_if]) == 1
        for name, number in items:
            out[name] = has_option(chosen, number).where(asked)

    out["sent_now"] = out["current"] - 3
    out["sent_future"] = out["future"] - 3

    out["personal_text"] = df["PERSONAL_MOST_IMPORTANT_HELP"]
    out["work_text"] = df["WORK_MOST_IMPORTANT_HELP"]
    return add_columns(df, out)


# ----------------------------------------------------------------- helpers
def first_listed_race(races):
    """Race as coded in the sample description.

    Multiracial if ticked, else the first race listed (answers list their options in option
    order).

    Args:
        races: The RACE options ticked (option numbers).

    Returns:
        "Multiracial", "White", "Black", "Asian" or "Other/NA".
    """
    if 6 in races:  # Multiracial
        return "Multiracial"
    first = min(races, default=None)
    return {1: "White", 2: "Black", 4: "Asian"}.get(first, "Other/NA")


def most_used_payer(df, chatbot):
    """Who pays for the most-used chatbot: the PAID_USE_<i> answer for it.

    Args:
        df: Respondents, answers as text.
        chatbot: The most-used chatbot (a LEVELS level), one per respondent.

    Returns:
        The PAID_USE option number; NaN if blank or the chatbot is not one of the five
        named chatbots (no paid-use question was asked about it).
    """
    payer = pd.Series(float("nan"), index=df.index)
    for name, (number,) in LEVELS["chatbot"][1].items():
        if (
            number in CHATBOT_KEYS
        ):  # PAID_USE_<i> is asked about the five named chatbots
            payer = payer.mask(
                chatbot.eq(name), option_number(df, f"PAID_USE_{number}")
            )
    return payer
