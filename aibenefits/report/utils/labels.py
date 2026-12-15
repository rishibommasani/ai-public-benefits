"""One set of names for the things that recur across figures and tables.

The things named are the ten household activity categories, the eight positive and eleven negative
effects, the six ways respondents did an activity before chatbots (alternatives), and the
regressors of the models (covariates) with their levels.

Figure scripts pass these functions to `utils.io.load(..., relabel={column: function})`, which
swaps in the names below, keeping any suffix such as " (n=633)" (written " (n = 633)") or " *".
A label that is not listed here raises an error. Table scripts use the same names, so a thing
is called the same in a figure and in a table.
"""

import re

from aibenefits.analysis.utils.recode import LEVELS

# Household activity categories, in the survey's order (and the taxonomy diagram's numbering).
# number: (name, survey wording, other wordings used in the results CSVs or the report code)
CATEGORIES = {
    1: (
        "Schoolwork and learning",
        "Schoolwork, studying, or self-directed learning",
        ["Learning"],
    ),
    2: ("Physical health", "Physical health", []),
    3: (
        "Relationships and communication",
        "Interpersonal relationships or communication",
        ["Interpersonal relationships"],
    ),
    4: ("Emotional and mental health", "Emotional and mental health", []),
    5: (
        "Shopping and trip planning",
        "Shopping, product research, or trip planning",
        [],
    ),
    6: ("Personal finances", "Personal finances, budgeting, or taxes", []),
    7: (
        "Government and administrative tasks",
        "Government, legal, insurance, or other administrative tasks",
        ["Administrative tasks"],
    ),
    8: (
        "Personal projects and hobbies",
        "Personal projects or hobbies",
        ["Projects and hobbies"],
    ),
    9: (
        "Chores, meals, and caregiving",
        "Household activities such as chores, meal preparation or child/elderly care",
        ["Household activities"],
    ),
    10: ("Job search", "Job search", []),
}

# Positive and negative effects: (name, survey wording, other wordings used in the results CSVs or the report code)
POSITIVE = [
    (
        "Increased curiosity",
        "Made me more curious or willing to explore new topics",
        [],
    ),
    (
        "Gained confidence to try new things",
        "Gave me confidence to attempt things I wouldn't have tried before",
        ["Confidence to attempt new things"],
    ),
    (
        "Felt less isolated or more supported",
        "Helped me feel less isolated or more supported",
        ["Less isolated or more supported"],
    ),
    (
        "Improved communication or expression",
        "Improved my ability to communicate or express my ideas",
        ["Improved communication"],
    ),
    (
        "Felt more in control of life or decisions",
        "Helped me feel more in control of my life or decisions",
        ["Greater sense of control"],
    ),
    ("Saved time", "Saved me time", []),
    ("Saved money", "Saved me money", []),
    ("Reduced anxiety or stress", "Reduced my anxiety or stress about a problem", []),
]
NEGATIVE = [
    (
        "Received incorrect information",
        "Received incorrect information",
        ["Incorrect information"],
    ),
    (
        "Felt emotionally dependent",
        "Felt emotionally dependent on it",
        ["Emotional dependence"],
    ),
    (
        "Spent more time than intended",
        "Spent more time than I intended using it",
        ["More time than intended"],
    ),
    (
        "Felt a loss of skills",
        "Felt like I was losing skills I previously had",
        ["Skill loss"],
    ),
    (
        "Regretted a decision based on its advice",
        "Made a decision I regretted based on its advice",
        ["Regretted decision"],
    ),
    (
        "Felt worse about oneself",
        "Felt worse about myself after interacting with it",
        [],
    ),
    (
        "Felt uncomfortable about data use",
        "Felt uncomfortable about what it might do with my data",
        ["Data privacy concern"],
    ),
    (
        "Experienced stigma from others",
        "Experienced negative stigma from others for using a chatbot",
        ["Stigma from others"],
    ),
    (
        "Felt pushed toward a product or view",
        "Felt it pushed me toward a product, service, or point of view",
        ["Steered toward a product or view"],
    ),
    (
        "Found responses biased or offensive",
        "Found its responses biased, offensive, or culturally tone-deaf",
        ["Biased or offensive responses"],
    ),
    (
        "Felt less capable at certain tasks",
        "Felt less capable to perform certain tasks I previously performed",
        ["Reduced capability"],
    ),
]
# The models' regressors: {analysis variable: name}
COVARIATES = {
    "age": "Age",
    "gender": "Gender",
    "income": "Household income",
    "education": "Education",
    "race": "Race",
    "hispanic": "Hispanic ethnicity",
    "party": "Party identification",
    "other_language": "Household language other than English",
    "chatbot": "Most-used chatbot",
    "frequency": "Use frequency",
    "n_chatbots": "Number of chatbots used",
    "work_use": "Uses most-used chatbot for work",
    "paid": "Pays for a chatbot",
}
# Names of the levels that are not shown as they are stored (utils/recode.py LEVELS):
# {variable: {level: name}}; a 0/1 or True/False level is Yes/No
LEVEL_NAMES = {
    "age": {"18-34": "18–34", "35-44": "35–44", "45-54": "45–54"},
    "gender": {"Other": "Non-binary / other / prefer not to say"},
    "income": {"<50k": "Under $50k", "50-99k": "$50k–$99k", "100k+": "$100k+"},
    "education": {"Graduate": "Graduate degree"},
    "race": {"Other": "Multiracial / other"},
}
# Alternatives, in the what-AI-replaces heatmap's order
ALTERNATIVES = [
    ("Professional", "Hiring a professional", ["A professional"]),
    (
        "Paid product or service",
        "Paying for a product, app, or service",
        ["A paid product or service"],
    ),
    ("Unpaid help", "Asking for unpaid help", []),
    ("Free resources", "Using free resources", []),
    ("Own effort", "Doing it entirely on my own", []),
    ("New activity", "Did not do this without chatbots", []),
]


def _lookup(entries):
    """Map every wording of each entry to its standard name.

    Args:
        entries: (name, survey wording, other wordings) triples.

    Returns:
        {wording: name}, the name itself included as a wording.
    """
    return {
        wording: name
        for name, survey, others in entries
        for wording in [name, survey, *others]
    }


_CATEGORY = _lookup(CATEGORIES.values())
_CATEGORY.update(
    {  # rows that are not a category
        "Very/extremely useful for at least one household activity": "Very/extremely useful for at least one household activity category",
        "All domains": "All categories",
        "In at least one category": "In at least one category",
    }
)
_EFFECT = _lookup(POSITIVE + NEGATIVE)
_EFFECT.update(
    {  # summary rows
        "At least one positive effect": "At least one positive effect",
        "Any benefit": "Any positive effect",
        "Average number of benefits": "Average number of positive effects",
        "Any negative effect": "Any negative effect",
        "At least one negative effect": "At least one negative effect",
        "Average number of negative effects": "Average number of negative effects",
    }
)
_ALTERNATIVE = _lookup(ALTERNATIVES)
_SUFFIX = re.compile(
    r"(?P<label>.+?)(?P<suffix> \*| \([\d,]+ new\)| \(n ?= ?[\d,]+\))?"
)


def _swap(text: str, names: dict) -> str:
    """Replace a label with its standard name, keeping its suffix.

    The suffix (" *", " (12 new)" or " (n=633)") is kept, its sample size restyled by
    count_style.

    Args:
        text: A label, possibly with a suffix.
        names: {wording: standard name}, from _lookup.

    Returns:
        The standard name followed by the suffix.

    Raises:
        KeyError: The label (without its suffix) is not in names.
    """
    m = _SUFFIX.fullmatch(text)
    if m["label"] not in names:
        raise KeyError(f"unknown label: {text!r}")
    return names[m["label"]] + count_style(m["suffix"] or "")


def count_style(text: str) -> str:
    """Write the sample sizes in a text as "n = 1850".

    That is, lowercase n, spaces around "=", and no thousands separator.

    Args:
        text: Text that may hold "n=1,850", "n = 1,850" and the like.

    Returns:
        The text with every sample size restyled.
    """
    return re.sub(r"n ?= ?([\d,]+)", lambda m: "n = " + m[1].replace(",", ""), text)


def category(text: str) -> str:
    """Standard name of a household activity category, keeping its suffix.

    Args:
        text: A category label from a figure's data.

    Returns:
        The standard name, with the label's suffix.
    """
    return _swap(text, _CATEGORY)


def effect(text: str) -> str:
    """Standard name of a positive or negative effect; "Benefit: ..." names its kind.

    A "Benefit: " or "Harm: " prefix becomes "Positive effect: " or "Negative effect: ".

    Args:
        text: An effect label from a figure's data, possibly with that prefix.

    Returns:
        The standard name, with the label's prefix and suffix.
    """
    for old, new in (
        ("Benefit: ", "Positive effect: "),
        ("Harm: ", "Negative effect: "),
    ):
        if text.startswith(old):
            return new + _swap(text[len(old) :], _EFFECT)
    return _swap(text, _EFFECT)


def alternative(text: str) -> str:
    """Standard name of an alternative (how the activity was done before chatbots).

    Args:
        text: An alternative label from a figure's data.

    Returns:
        The standard name, with the label's suffix.
    """
    return _swap(text, _ALTERNATIVE)


def chatbot(text: str) -> str:
    """Drop the developer: "Claude (by Anthropic)" -> "Claude".

    Args:
        text: A chatbot label.

    Returns:
        The label without " (by <developer>)".
    """
    return re.sub(r" \(by (OpenAI|Anthropic|Google|xAI|Meta)\)", "", text)


def level(variable: str, value) -> str:
    """Name of a level of a covariate: "Under $50k", "18–34", "Yes".

    Args:
        variable: The covariate (a key of COVARIATES).
        value: The level, as stored in the results (1/0 and True/False are Yes/No).

    Returns:
        The name, with chatbot names standardized; a level without a name is shown as stored.
    """
    text = {"1": "Yes", "0": "No", "True": "Yes", "False": "No"}.get(
        str(value), str(value)
    )
    return chatbot(LEVEL_NAMES.get(variable, {}).get(text, text))


def reference_level(variable: str) -> str:
    """Name of the reference level of a categorical covariate (the first of its LEVELS).

    Args:
        variable: A covariate with a LEVELS grouping.

    Returns:
        The reference level's name.
    """
    return level(variable, next(iter(LEVELS[variable][1])))


def measure(text: str) -> str:
    """The lapsed-vs-current measure labels (their line breaks are the two characters \\n).

    Args:
        text: A measure label.

    Returns:
        The label with "more benefits" written "more positive effects".
    """
    return text.replace("more benefits", "more positive effects")
