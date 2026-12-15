"""Turning the samples' text answers into analysis variables.

Every sample holds each answer as its codebook text, and a select-all answer as its
options' texts joined by commas (options can contain commas themselves, so
codebook.selected splits them by matching whole option texts). The helpers here pick
out options by their option numbers in the codebook, so no answer text is retyped; an
option number is written where it is used, with a comment naming the answer.

The module's globals are only what several sections share: the short names in column
names (CHATBOT_KEYS, DOMAIN_KEYS, SUBSTITUTE_KEYS, BENEFIT_KEYS, HARM_KEYS, each
{option number: short name}) and the effects' columns (BENEFIT_INDICATORS, HARM_INDICATORS),
the domains' labels (DOMAIN_LABELS), the main specification's groupings (LEVELS) and the
chatbots compared one by one (MAIN_CHATBOTS), its regressor blocks (DEMOGRAPHICS,
CHATBOT_FIXED_EFFECTS, USAGE, DOMAIN_INDICATORS, MAIN_SPECIFICATION; DEMOGRAPHICS are every
section's demographic controls), and the variables behind DEMOGRAPHICS with their labels
(DEMOGRAPHIC_VARIABLES, DEMOGRAPHIC_LABELS). Every dummy is made by dummies()
(pd.get_dummies) and named variable=level (dummy_columns() lists the names); every
select-all indicator is made by option_flags() and named prefix_key; every grouping of
options into levels is made by group_options().

The demographic, chatbot and usage coding here is the one of the main specification of the
Consumer AI Benefits Index (composite_index), and every section uses it: the level
groupings below (reference level first, LEVELS and levels()) and the main specification's
dummies (main_spec_indicators). A respondent who leaves one of these covariates
blank is dropped, as in the regression sample's covariate check
(sample/quality_checks.py), not counted in a reference level. Each section's
README notes, in its methods, the main places where it groups these answers differently.

Every section's data.py builds its variables the same way: recode(df) fills one
{column: values} dict from the block builders below, in this order, and ends with
add_columns(df, out):

    demographics          the main specification's levels, hispanic, other_language
    chatbot_flags         chatbot (level), aware_/tried_/pastmo_<chatbot>, n_tried
    usage                 frequency (level), n_chatbots, work_use, paid, pays_personally,
                          second_chatbot
    main_spec_indicators  the main specification's dummies (from the three above)
    domain_flags          use_<domain>, useful_<domain>, n_domains (, sub_<option>_<domain>)
    effect_flags          benefit_<item>, harm_<item>, n_benefits, n_harms, no_benefits, no_harms
    sentiment             current, future (1-5), positive_now, positive_future, negative_now

The effects and substitution variables are missing where the sample's item-level validity
column is False (sample/quality_checks.py), so a descriptive statistic on the core
sample drops only the unusable answer. In the model samples every answer is valid.

Missing answers follow one rule in every section:
  - A blank answer is NaN in every variable made from it, never 0, "no" or a reference
    level; so is a count or mean over the options of a blank or invalid question.
  - A question the respondent was not asked (skip logic) is NaN too, and a statistic of it
    is over those asked. The exceptions are commented where they are made: a value the skip
    implies (a non-user does not find a domain very useful), and, in a model, a 0 for the
    not-asked when the model holds the indicator of who was not asked.
  - An offered answer is an answer ("N/A, I am not working", "Neutral or unsure"), and so
    is an explicit refusal, "Prefer not to respond" (income) or "Prefer not to say"
    (gender). In the models a refusal is a level (income) or part of one (gender Other),
    as in LEVELS; in a descriptive share or test it is an answer that is not the trait (0).
  - A descriptive share is over everyone in its base (the sample, or the group) who was
    asked the question, answered it, and whose answer passes its quality check
    (sample/quality_checks.py, item by item). A blank answer
    leaves the denominator, and so does an answer that fails its check: an effects answer
    with "None of these" ticked together with an effect, or a substitution answer with "did
    not do this before" ticked together with a substitute. The row's n_missing counts
    them, so n + n_missing is everyone asked. (Using no personal-use domain is an answer,
    not a failure.) Means, percentiles and tests are over the same answers. Models use
    complete cases (utils/stats.py). census_comparison alone keeps every respondent in N,
    with nonresponse as its own row, to benchmark the whole sample.
"""

import pandas as pd

from aibenefits.sample.codebook import (
    CODEBOOK,
    DOMAINS,
    NEGATIVE_NONE_OF_THESE,
    NET_SCORE,
    POSITIVE_NONE_OF_THESE,
    USEFULNESS_0_4,
    selected,
)

# ----------------------------------------------------------------- short names
# The short names used in column names, {option number: short name}
CHATBOT_KEYS = {1: "chatgpt", 2: "claude", 3: "gemini", 4: "meta_ai", 5: "grok"}
DOMAIN_KEYS = {  # PERSONAL_USE_CASES; the follow-ups are PERSONAL_<codebook DOMAINS>_*
    1: "schoolwork",
    2: "physical_health",
    3: "relationships",
    4: "emotional_health",
    5: "shopping_travel",
    6: "finances",
    7: "administrative",
    8: "hobbies",
    9: "household",
    10: "job_search",
}
# The domains' labels in tables and figures, {domain key: label}
DOMAIN_LABELS = {
    "schoolwork": "Schoolwork and learning",
    "physical_health": "Physical health",
    "relationships": "Relationships and communication",
    "emotional_health": "Emotional and mental health",
    "shopping_travel": "Shopping and trip planning",
    "finances": "Personal finances",
    "administrative": "Government and administrative tasks",
    "hobbies": "Personal projects and hobbies",
    "household": "Chores, meals, and caregiving",
    "job_search": "Job search",
}
SUBSTITUTE_KEYS = {  # PERSONAL_<DOMAIN>_SUBSTITUTES
    1: "professional",
    2: "unpaid_help",
    3: "paid_product",
    4: "free_resources",
    5: "own_effort",
    6: "new_activity",
}
BENEFIT_KEYS = {  # POSITIVE_EFFECTS_SELECT_ALL ("None of these" left out)
    1: "curious",
    2: "confidence",
    3: "less_isolated",
    4: "communicate",
    5: "more_control",
    6: "saved_time",
    7: "saved_money",
    8: "less_anxiety",
}
HARM_KEYS = {  # NEGATIVE_EFFECTS_SELECT_ALL ("None of these" left out)
    1: "incorrect_info",
    2: "regret",
    3: "less_capable",
    4: "losing_skills",
    5: "too_much_time",
    6: "data_privacy",
    7: "biased",
    8: "dependent",
    9: "pushed",
    10: "felt_worse",
    12: "stigma",
}
# The effects' indicator columns (effect_flags), in option order
BENEFIT_INDICATORS = [f"benefit_{key}" for key in BENEFIT_KEYS.values()]
HARM_INDICATORS = [f"harm_{key}" for key in HARM_KEYS.values()]

# ----------------------------------------------------------------- levels
# The main specification's groupings: {analysis variable: (CODEBOOK column,
# {level: option numbers})}, reference level first. 55+ includes "85 or older"; Other
# gender is non-binary/third gender/other and prefer not to say; "Prefer not to respond"
# is its own income level; White, Black and Asian only when ticked alone (race_number);
# the three least frequent uses are pooled into the reference.
LEVELS = {
    "age": ("AGE", {"18-34": [1, 2], "35-44": [3], "45-54": [4], "55+": [5, 6, 7, 8]}),
    "gender": ("GENDER", {"Female": [2], "Male": [1], "Other": [3, 4]}),
    "income": (
        "HOUSEHOLD_INCOME",
        {
            "<50k": [1, 2, 3, 4],
            "50-99k": [5],
            "100k+": [6, 7, 8],
            "Prefer not to respond": [9],
        },
    ),
    "education": (
        "EDUCATION",
        {"Below bachelor's": [1, 2, 3, 4], "Bachelor's": [5], "Graduate": [6, 7, 8]},
    ),
    "race": ("RACE", {"White": [1], "Black": [2], "Asian": [4], "Other": [3, 5, 6, 7]}),
    "hispanic": ("HISPANIC", {"Not Hispanic": [2], "Hispanic": [1]}),
    "party": (
        "PARTY_ID",
        {"Democrat": [2], "Independent": [3], "Republican": [1], "Something else": [4]},
    ),
    "language": (
        "HOUSEHOLD_LANGUAGE",
        {"No": [2], "Yes": [1]},
    ),  # another language at home
    "frequency": (
        "USE_FREQUENCY",
        {
            "About once a week or less": [4, 5, 6],
            "A few times a week": [3],
            "About once a day": [2],
            "Multiple times a day": [1],
        },
    ),
    "chatbot": (
        "MOST_USED_CHATBOT",
        {
            "ChatGPT": [1],
            "Claude": [2],
            "Gemini": [3],
            "Meta AI": [4],
            "Grok": [5],
            "Other": [6],
        },
    ),
}
# The most-used chatbots compared one by one (chatbot levels); Meta AI, Grok and Other have
# too few users
MAIN_CHATBOTS = ["ChatGPT", "Gemini", "Claude"]
# The chatbot fixed effects pool Meta AI and Grok (36 and 29 regression-sample users) into
# Other: their levels, the reference first
CHATBOT_FE_LEVELS = ["ChatGPT", "Claude", "Gemini", "Other"]
CHATBOT_FE_POOLED = {"Meta AI": "Other", "Grok": "Other"}


def dummy_columns(name, levels=None):
    """The names of a variable's dummies (dummies()), the reference level left out.

    Args:
        name: The variable's name.
        levels: Its levels, the reference first (default: its LEVELS grouping).

    Returns:
        [name=level for every level but the first].
    """
    levels = LEVELS[name][1] if levels is None else levels
    return [f"{name}={level}" for level in list(levels)[1:]]


# ----------------------------------------------------------------- main specification
# Its regressor blocks: the dummies of each LEVELS grouping (main_spec_indicators), named
# variable=level, the first level the reference (18-34, female, under $50k, below
# bachelor's, White, Democrat; ChatGPT; about once a week or less), and 0/1 columns.
DEMOGRAPHICS = [
    *(
        column
        for name in ["age", "gender", "income", "education", "race"]
        for column in dummy_columns(name)
    ),
    "hispanic",
    *dummy_columns("party"),
    "other_language",
]
CHATBOT_FIXED_EFFECTS = dummy_columns("chatbot", CHATBOT_FE_LEVELS)
USAGE = [*dummy_columns("frequency"), "n_chatbots", "work_use", "paid"]
DOMAIN_INDICATORS = [f"use_{key}" for key in DOMAIN_KEYS.values()]
MAIN_SPECIFICATION = DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS + USAGE + DOMAIN_INDICATORS
# The demographic variables behind DEMOGRAPHICS, in its order, and their labels in tables
DEMOGRAPHIC_LABELS = {
    "age": "Age",
    "gender": "Gender",
    "income": "Household income",
    "education": "Education",
    "race": "Race",
    "hispanic": "Hispanic ethnicity",
    "party": "Party identification",
    "other_language": "Household language",
}
DEMOGRAPHIC_VARIABLES = list(DEMOGRAPHIC_LABELS)


# ----------------------------------------------------------------- reading answers
def ticked(df, column):
    """Each answer to a select-all question as the set of option numbers ticked.

    Args:
        df: Respondents, answers as text.
        column: A select-all CODEBOOK column.

    Returns:
        A Series of sets of option numbers, NaN where the answer is blank.
    """
    return df[column].map(lambda answer: selected(answer, column), na_action="ignore")


def has_option(sets, number):
    """Whether an option is among the options ticked.

    Args:
        sets: The options ticked (ticked()).
        number: An option number.

    Returns:
        1.0 where the option is ticked, 0.0 where it is not, NaN where the answer is blank.
    """
    return sets.map(lambda s: float(number in s), na_action="ignore").astype(float)


def option_flags(sets, keys, prefix, valid=None):
    """One indicator per option of a select-all question (has_option), named prefix_key.

    Args:
        sets: The options ticked (ticked()).
        keys: {option number: short name}, e.g. BENEFIT_KEYS.
        prefix: The columns' prefix, e.g. "benefit".
        valid: The answer's validity column (validity()); None if every answer is valid.

    Returns:
        {prefix_key: 1.0/0.0}, in keys' order; NaN where the answer is blank or not valid.
    """
    flags = {
        f"{prefix}_{key}": has_option(sets, number) for number, key in keys.items()
    }
    if valid is None:
        return flags
    return {column: values.where(valid) for column, values in flags.items()}


def validity(df, column):
    """An item-level validity column of the samples (sample/quality_checks.py).

    Args:
        df: Respondents, as read from a sample.
        column: A validity column of quality_checks.add_validity.

    Returns:
        The column, as bool.

    Raises:
        KeyError: If the sample lacks the validity column.
        ValueError: If the column has missing values.
    """
    if column not in df:
        raise KeyError(
            f"{column} is missing: rebuild the samples (scripts/build_samples.sh)"
        )
    if df[column].isna().any():
        raise ValueError(
            f"{column} has missing values: rebuild the samples (scripts/build_samples.sh)"
        )
    return df[column].astype(bool)


def option_number(df, column):
    """Each answer to a single-choice question as its option number.

    Args:
        df: Respondents, answers as text.
        column: A single-choice CODEBOOK column.

    Returns:
        A Series of option numbers, NaN where the answer is blank.
    """
    return df[column].map({label: number for number, label in CODEBOOK[column].items()})


def is_option(df, column, numbers):
    """Whether the answer to a single-choice question is one of the given options.

    Args:
        df: Respondents, answers as text.
        column: A single-choice CODEBOOK column.
        numbers: Option numbers.

    Returns:
        1.0 where the answer is one of the options, 0.0 where it is another, NaN where it is
        blank.
    """
    return (
        option_number(df, column).isin(numbers).astype(float).where(df[column].notna())
    )


def strict_map(series, mapping, name):
    """series.map(mapping), raising if a non-blank value is not a key of mapping.

    Args:
        series: The answers.
        mapping: {answer: value}.
        name: The column's name, for the error message.

    Returns:
        The mapped values.

    Raises:
        ValueError: If an answer is not in mapping.
    """
    unknown = set(series.dropna().unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Unrecognized {name} value(s): {unknown}")
    return series.map(mapping)


def dummies(values, levels, name):
    """0/1 indicators of every level but the first (the reference), by pd.get_dummies.

    Args:
        values: The variable, as level names (NaN if blank).
        levels: Its levels, the reference first.
        name: The variable's name; the indicators are named name=level.

    Returns:
        {name=level: 1.0/0.0}, NaN where the variable is blank.

    Raises:
        ValueError: If a value is not one of levels.
    """
    values = strict_map(pd.Series(values), {level: level for level in levels}, name)
    out = pd.get_dummies(
        pd.Categorical(values, categories=levels),
        prefix=name,
        prefix_sep="=",
        dtype=float,
    )
    out = out.drop(columns=f"{name}={levels[0]}").set_axis(values.index)
    out[values.isna()] = float("nan")
    return out.to_dict("series")


def race_number(df):
    """The race option ticked, as one option number.

    Args:
        df: Respondents, answers as text.

    Returns:
        The RACE option ticked; 6 (Multi-racial) if several races are ticked; NaN if blank.
    """

    def one(s):
        """The single option of a set of RACE options (6 if several), NaN if empty.

        Args:
            s: The RACE options ticked.

        Returns:
            An option number, or NaN.
        """
        if not s:
            return float("nan")
        return next(iter(s)) if len(s) == 1 else 6

    return ticked(df, "RACE").map(one, na_action="ignore")


def group_options(numbers, groups):
    """Option numbers grouped into levels.

    Args:
        numbers: Option numbers (option_number, race_number), NaN if blank.
        groups: {level: option numbers}.

    Returns:
        A Series of level names; NaN where the answer is blank or its option is in no level.
    """
    level_of = {n: level for level, ns in groups.items() for n in ns}
    return numbers.map(level_of)


def levels(df, name):
    """The analysis variable `name` of LEVELS, grouped into its levels (NaN if blank).

    Args:
        df: Respondents, answers as text.
        name: A key of LEVELS.

    Returns:
        The level of each respondent, as a Series of level names.
    """
    column, groups = LEVELS[name]
    numbers = race_number(df) if column == "RACE" else option_number(df, column)
    return group_options(numbers, groups)


def wording(column):
    """The survey wording of an indicator column.

    Args:
        column: A use_<domain>, benefit_<item> or harm_<item> column.

    Returns:
        The answer option's text in the codebook.
    """
    prefix, key = column.split("_", 1)
    keys, question = {
        "use": (DOMAIN_KEYS, "PERSONAL_USE_CASES"),
        "benefit": (BENEFIT_KEYS, "POSITIVE_EFFECTS_SELECT_ALL"),
        "harm": (HARM_KEYS, "NEGATIVE_EFFECTS_SELECT_ALL"),
    }[prefix]
    number = next(n for n, k in keys.items() if k == key)
    return CODEBOOK[question][number]


# ----------------------------------------------------------------- recode blocks
def demographics(df):
    """The demographic variables (the levels behind DEMOGRAPHICS).

    Args:
        df: Respondents, answers as text.

    Returns:
        {column: values}: age, gender, income, education, race and party as level names
        (LEVELS), hispanic and other_language as 1.0/0.0; NaN where the answer is blank.
    """
    out = {
        name: levels(df, name)
        for name in ["age", "gender", "income", "education", "race", "party"]
    }
    out["hispanic"] = levels(df, "hispanic").map({"Hispanic": 1.0, "Not Hispanic": 0.0})
    out["other_language"] = levels(df, "language").map({"Yes": 1.0, "No": 0.0})
    return out


def chatbot_flags(df):
    """The most-used chatbot, and which named chatbots the respondent knows, tried and uses.

    Args:
        df: Respondents, answers as text.

    Returns:
        {column: values}: chatbot (a LEVELS level); aware_<key>, tried_<key> and
        pastmo_<key> (1.0/0.0, NaN if the question is blank) for each chatbot of
        CHATBOT_KEYS; n_tried, the number of them tried.
    """
    aware = option_flags(ticked(df, "AWARENESS_CHATBOTS"), CHATBOT_KEYS, "aware")
    tried = option_flags(ticked(df, "TRIAL_CHATBOTS"), CHATBOT_KEYS, "tried")
    past_month = option_flags(ticked(df, "USED_PAST_MONTH"), CHATBOT_KEYS, "pastmo")
    return {
        "chatbot": levels(df, "chatbot"),
        **aware,
        **tried,
        **past_month,
        "n_tried": sum(tried.values()),
    }


def usage(df):
    """How often and how the respondent uses chatbots.

    Args:
        df: Respondents, answers as text.

    Returns:
        {column: values}:
            frequency: a LEVELS level;
            n_chatbots: the number of chatbots used in the past month (NaN if blank);
            work_use: uses the most-used chatbot for work (1.0/0.0);
            paid: anyone pays for any chatbot (1.0/0.0; NaN if any PAID_USE answer is
                blank);
            pays_personally: pays > $0 a month for the most-used chatbot (1.0/0.0);
            second_chatbot: regularly uses another chatbot (1.0/0.0).
        Each is NaN where its answer is blank.
    """
    n_used = ticked(df, "USED_PAST_MONTH").map(len, na_action="ignore").astype(float)
    # PAID_USE_<i>: the respondent, an employer, friend/family or other entity pays
    paid = [is_option(df, f"PAID_USE_{i}", [1, 2, 3, 4]) for i in CHATBOT_KEYS]
    return {
        "frequency": levels(df, "frequency"),
        "n_chatbots": n_used,
        "work_use": is_option(
            df, "WORK_USE_MOST_USED", [1, 2]
        ),  # yes, frequently/occasionally
        "paid": pd.concat(paid, axis=1).max(axis=1, skipna=False),
        "pays_personally": is_option(
            df, "PRICE_MOST_USED_CHATBOT", [2, 3, 4, 5, 6]
        ),  # > $0
        "second_chatbot": is_option(df, "SINGLE_CHATBOT_DOMINANT", [1]),  # yes
    }


def main_spec_indicators(out):
    """The dummies of the main specification's groupings (DEMOGRAPHICS, CHATBOT_FIXED_EFFECTS, USAGE).

    Args:
        out: The columns made so far: those of demographics, chatbot_flags and usage.

    Returns:
        {variable=level: 1.0/0.0} (dummies); NaN where the variable is blank.
    """
    indicators = {}
    for name in [
        "age",
        "gender",
        "income",
        "education",
        "race",
        "party",
        "frequency",
    ]:
        indicators.update(dummies(out[name], list(LEVELS[name][1]), name))
    # Meta AI and Grok pooled into Other (CHATBOT_FE_POOLED)
    pooled = pd.Series(out["chatbot"]).replace(CHATBOT_FE_POOLED)
    indicators.update(dummies(pooled, CHATBOT_FE_LEVELS, "chatbot"))
    return indicators


def domain_flags(df, substitutes=False):
    """The personal-use domains used, how useful each is and what it replaced.

    Args:
        df: Respondents, answers as text.
        substitutes: Add the substitutes of each domain.

    Returns:
        {column: values}: use_<key> (1.0/0.0, NaN if PERSONAL_USE_CASES is blank) and
        useful_<key> (0-4) for each domain of DOMAIN_KEYS; n_domains, the number used; with `substitutes`,
        sub_<option key>_<domain key> (1.0/0.0) for each SUBSTITUTE_KEYS option. Usefulness
        and substitutes are NaN where the domain is not used or the answer is not valid
        (blank usefulness; substitutes_valid_<domain> False, see
        sample/quality_checks.py).
    """
    uses = option_flags(ticked(df, "PERSONAL_USE_CASES"), DOMAIN_KEYS, "use")
    out = {**uses}
    for number, key in DOMAIN_KEYS.items():
        prefix = f"PERSONAL_{DOMAINS[number - 1]}"
        used = uses[f"use_{key}"]
        out[f"useful_{key}"] = strict_map(
            df[f"{prefix}_USEFULNESS"], USEFULNESS_0_4, f"{prefix}_USEFULNESS"
        ).where(used == 1)
        if substitutes:
            chosen = ticked(df, f"{prefix}_SUBSTITUTES")
            valid = validity(df, f"substitutes_valid_{DOMAINS[number - 1].lower()}")
            for option, option_key in SUBSTITUTE_KEYS.items():
                out[f"sub_{option_key}_{key}"] = has_option(chosen, option).where(valid)
    out["n_domains"] = sum(uses.values())
    return out


def effect_flags(df):
    """The positive and negative effects ticked.

    Args:
        df: Respondents, answers as text.

    Returns:
        {column: values}: benefit_<key> for each BENEFIT_KEYS item and harm_<key> for
        each HARM_KEYS item (1.0/0.0); n_benefits and n_harms, the number ticked;
        no_benefits and no_harms, "None of these" ticked (1.0/0.0). The positive
        (negative) columns are NaN where positive_effects_valid (negative_effects_valid)
        is False: the answer is blank or ticks "None of these" with another effect.
    """
    benefits = ticked(df, "POSITIVE_EFFECTS_SELECT_ALL")
    harms = ticked(df, "NEGATIVE_EFFECTS_SELECT_ALL")
    benefits_valid = validity(df, "positive_effects_valid")
    harms_valid = validity(df, "negative_effects_valid")
    benefit_flags = option_flags(benefits, BENEFIT_KEYS, "benefit", benefits_valid)
    harm_flags = option_flags(harms, HARM_KEYS, "harm", harms_valid)
    return {
        **benefit_flags,
        **harm_flags,
        "n_benefits": sum(benefit_flags.values()),
        "n_harms": sum(harm_flags.values()),
        "no_benefits": has_option(benefits, POSITIVE_NONE_OF_THESE).where(
            benefits_valid
        ),
        "no_harms": has_option(harms, NEGATIVE_NONE_OF_THESE).where(harms_valid),
    }


def sentiment(df):
    """The net-impact ratings, today (CURRENT_NET) and in three years (FUTURE_NET).

    Args:
        df: Respondents, answers as text.

    Returns:
        {column: values}: current and future scored 1 (strongly negative) to 5 (strongly
        positive) with NET_SCORE; positive_now, positive_future and negative_now
        (1.0/0.0); NaN if blank.
    """
    return {
        "current": strict_map(df["CURRENT_NET"], NET_SCORE, "CURRENT_NET"),
        "future": strict_map(df["FUTURE_NET"], NET_SCORE, "FUTURE_NET"),
        "positive_now": is_option(
            df, "CURRENT_NET", [1, 2]
        ),  # strongly/somewhat positive
        "positive_future": is_option(df, "FUTURE_NET", [1, 2]),
        "negative_now": is_option(
            df, "CURRENT_NET", [4, 5]
        ),  # somewhat/strongly negative
    }


def add_columns(df, out):
    """A copy of df with the recoded columns added.

    Args:
        df: Respondents, answers as text.
        out: {column: values}, from the blocks above and the section's own coding.

    Returns:
        A new DataFrame: df's columns, then out's.

    Raises:
        ValueError: If a recoded column already exists in df.
    """
    clash = sorted(set(out) & set(df.columns))
    if clash:
        raise ValueError(f"Recoded columns already in the sample: {clash}")
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)
