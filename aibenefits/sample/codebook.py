"""Survey questions and codebook: every question's answer options, in order.

The Qualtrics export, and every sample built from it, holds each answer as its option
text, and a select-all answer as its options' texts joined by commas. The codebook keys
each option by its Qualtrics option number, which only fixes the options' order (scale
order, and each domain's position in DOMAINS); the data never holds these numbers.

The single copy of the codebook. build_samples.py uses it to read the samples' answers;
the analyses import it.
"""

import pandas as pd

# ---------------------------------------------------------------------------
# Survey questions
# ---------------------------------------------------------------------------

# The ten personal-use domains, in the order of their options (1 to 10) in
# PERSONAL_USE_CASES. Each domain has three follow-up questions:
#   PERSONAL_<DOMAIN>_USEFULNESS   how useful the chatbot is
#   PERSONAL_<DOMAIN>_SUBSTITUTES  how the respondent did this before chatbots
#   PERSONAL_<DOMAIN>_COMPARATIVE  how the chatbot compares to that
DOMAINS = [
    "SCHOOLWORK",
    "PHYSICAL_HEALTH",
    "RELATIONSHIPS_COMMUNICATION",
    "EMOTIONAL_MENTAL_HEALTH",
    "SHOPPING_TRIP_PLANNING",
    "FINANCES",
    "ADMINISTRATIVE",
    "HOBBIES",
    "HOUSEHOLD",
    "JOB_SEARCH",
]

# Options with a special meaning (option numbers).
POSITIVE_NONE_OF_THESE = 9  # POSITIVE_EFFECTS_SELECT_ALL
NEGATIVE_NONE_OF_THESE = 11  # NEGATIVE_EFFECTS_SELECT_ALL
DID_NOT_DO_THIS_BEFORE = 6  # PERSONAL_<DOMAIN>_SUBSTITUTES


# ---------------------------------------------------------------------------
# Codebook: each column's options, {option number: option text}
# ---------------------------------------------------------------------------

USEFULNESS_LABELS = {
    1: "Not useful",
    2: "Slightly useful",
    3: "Moderately useful",
    4: "Very useful",
    5: "Extremely useful",
}

SUBSTITUTES_LABELS = {
    1: "Hiring a professional",
    2: "Asking for unpaid help (in person or online)",
    3: "Paying for a product, app, or service",
    4: "Using free resources (such as online tutorials or books)",
    5: "Doing it entirely on my own without help or tools",
    6: "I did not do this activity without chatbots",
}

COMPARATIVE_LABELS = {
    1: "Much more useful",
    2: "Slightly more useful",
    3: "Similarly useful",
    4: "Slightly less useful",
    5: "Much less useful",
    6: "There is no alternative",
}

PAID_USE_LABELS = {
    1: "Yes",
    2: "No, my employer pays",
    3: "No, my friend/family member pays",
    4: "No, an entity besides my employer/friends/family pays",
    5: "No, I use a free tier",
    6: "N/A, I do not use this chatbot",
}

CODEBOOK = {
    "AGE": {
        1: "18 - 24",
        2: "25 - 34",
        3: "35 - 44",
        4: "45 - 54",
        5: "55 - 64",
        6: "65 - 74",
        7: "75 - 84",
        8: "85 or older",
    },
    "GENDER": {
        1: "Male",
        2: "Female",
        3: "Non-binary/third gender/other",
        4: "Prefer not to say",
    },
    "HOUSEHOLD_INCOME": {
        1: "Less than $10,000",
        2: "$10,000 to $14,999",
        3: "$15,000 to $24,999",
        4: "$25,000 to $49,999",
        5: "$50,000 to $99,999",
        6: "$100,000 to $149,999",
        7: "$150,000 to $199,999",
        8: "$200,000 or more",
        9: "Prefer not to respond",
    },
    "EDUCATION": {
        1: "Less than high school degree",
        2: "High school graduate (high school diploma or equivalent including GED)",
        3: "Some college but no degree",
        4: "Associate degree in college (2-year)",
        5: "Bachelor's degree in college (4-year)",
        6: "Master's degree",
        7: "Doctoral degree",
        8: "Professional degree (JD, MD)",
    },
    "RACE": {
        1: "White",
        2: "Black or African American",
        3: "American Indian or Alaska Native",
        4: "Asian",
        5: "Native Hawaiian or Other Pacific Islander",
        6: "Multi-racial",
        7: "Other",
    },
    "HISPANIC": {1: "Spanish, Hispanic, or Latino", 2: "None of these"},
    "PARTY_ID": {1: "Republican", 2: "Democrat", 3: "Independent", 4: "Something else"},
    "HOUSEHOLD_LANGUAGE": {1: "Yes", 2: "No"},
    "MOST_USED_CHATBOT": {
        1: "ChatGPT (by OpenAI)",
        2: "Claude (by Anthropic)",
        3: "Gemini (by Google)",
        4: "Meta AI (by Meta)",
        5: "Grok (by xAI/SpaceX)",
        6: "Other",
    },
    "USED_PAST_MONTH": {
        1: "ChatGPT (by OpenAI). This can include ChatGPT or Codex used via ChatGPT.com, OpenAI Codex or other OpenAI apps.",
        2: "Claude (by Anthropic). This can include Claude used via Claude.AI website, Claude Code or other Anthropic apps.",
        3: "Gemini (by Google). This can include Gemini used via gemini.google.com or via integration into Google services.",
        4: "Meta AI (by Meta). This can include Meta AI used via Meta.AI website, Facebook, Instagram, or WhatsApp.",
        5: "Grok (by xAI/SpaceX). This can include Grok used via the X chat interface.",
        6: "Other",
    },
    "USE_FREQUENCY": {
        1: "Multiple times a day",
        2: "About once a day",
        3: "A few times a week",
        4: "About once a week",
        5: "A few times a month",
        6: "Less than once a month",
    },
    "USE_TIME_WEEK": {
        1: "Less than 15 minutes",
        2: "15–30 minutes",
        3: "30 minutes to 1 hour",
        4: "1–3 hours",
        5: "3–5 hours",
        6: "5-10 hours",
        7: "10-20 hours",
        8: "More than 20 hours",
    },
    "USE_DURATION": {
        1: "Less than 3 months",
        2: "3–6 months",
        3: "6–12 months",
        4: "1–2 years",
        5: "More than 2 years",
    },
    "WORK_USE_MOST_USED": {
        1: "Yes, frequently",
        2: "Yes, occasionally",
        3: "No",
        4: "N/A, I am not working.",
    },
    "POSITIVE_EFFECTS_SELECT_ALL": {
        1: "Made me more curious or willing to explore new topics",
        2: "Gave me confidence to attempt things I wouldn't have tried before",
        3: "Helped me feel less isolated or more supported",
        4: "Improved my ability to communicate or express my ideas",
        5: "Helped me feel more in control of my life or decisions",
        6: "Saved me time",
        7: "Saved me money",
        8: "Reduced my anxiety or stress about a problem",
        9: "None of these",
    },
    "NEGATIVE_EFFECTS_SELECT_ALL": {
        1: "Received incorrect information",
        2: "Made a decision I regretted based on its advice",
        3: "Felt less capable to perform certain tasks I previously performed",
        4: "Felt like I was losing skills I previously had",
        5: "Spent more time than I intended using it",
        6: "Felt uncomfortable about what it might do with my data",
        7: "Found its responses biased, offensive, or culturally tone-deaf",
        8: "Felt emotionally dependent on it",
        9: "Felt it pushed me toward a product, service, or point of view",
        10: "Felt worse about myself after interacting with it",
        11: "None of these",
        12: "Experienced negative stigma from others for using a chatbot",
    },
    "PERSONAL_USE_CASES": {
        1: "Schoolwork, studying, or self-directed learning",
        2: "Physical health",
        3: "Interpersonal relationships or communication",
        4: "Emotional and mental health",
        5: "Shopping, product research, or trip planning",
        6: "Personal finances, budgeting, or taxes",
        7: "Government, legal, insurance, or other administrative tasks",
        8: "Personal projects or hobbies",
        9: "Household activities such as chores, meal preparation or child/elderly care",
        10: "Job search",
        11: "Other",
        12: "None of the above",
    },
}

for domain in DOMAINS:
    CODEBOOK[f"PERSONAL_{domain}_USEFULNESS"] = USEFULNESS_LABELS
    CODEBOOK[f"PERSONAL_{domain}_SUBSTITUTES"] = SUBSTITUTES_LABELS
    CODEBOOK[f"PERSONAL_{domain}_COMPARATIVE"] = COMPARATIVE_LABELS

for i in range(1, 6):
    CODEBOOK[f"PAID_USE_{i}"] = PAID_USE_LABELS


# The remaining columns: chatbot use, awareness and trial, the net-impact ratings,
# ideology, the reasons for using one or several chatbots, personal use and price.
NAMED_CHATBOTS = {
    1: "ChatGPT (by OpenAI)",
    2: "Claude (by Anthropic)",
    3: "Gemini (by Google)",
    4: "Meta AI (by Meta)",
    5: "Grok (by xAI/SpaceX)",
}
NET_LABELS = {
    1: "Strongly positive",
    2: "Somewhat positive",
    3: "Neutral or unsure",
    4: "Somewhat negative",
    5: "Strongly negative",
}
CODEBOOK.update(
    {
        "EVER_USED_CHATBOT": {
            1: "I currently use an AI chatbot",
            2: "I have used an AI chatbot but not in the last 90 days",
            3: "I have never used an AI chatbot but am familiar with what they are",
            5: "I have never used an AI chatbot and do not know what they are",
        },
        "AWARENESS_CHATBOTS": NAMED_CHATBOTS,
        "TRIAL_CHATBOTS": CODEBOOK["USED_PAST_MONTH"],  # same option list, same order
        "CURRENT_NET": NET_LABELS,
        "FUTURE_NET": NET_LABELS,
        "IDEOLOGY": {
            1: "Very conservative",
            2: "Somewhat conservative",
            3: "Slightly conservative",
            4: "Moderate; middle of the road",
            5: "Slightly liberal",
            6: "Somewhat liberal",
            7: "Very liberal",
        },
        # "Do you regularly use another chatbot besides your most-used chatbot?"
        "SINGLE_CHATBOT_DOMINANT": {1: "Yes", 2: "No"},
        "SINGLE_CHATBOT_REASON": {
            1: "It is cheaper for me",
            2: "It supports uses that other chatbots I have tried cannot address",
            3: "It is more accurate or trustworthy",
            4: "It better understands emotions",
            5: "It responds with a style I prefer",
            6: "I trust its developer to protect my data",
            7: "I like the reputation of its developer",
            8: "I don’t have any specific reasons.",
            9: "Other",
            10: "It is the one I feel most familiar with and most comfortable using",
            11: "It is the one I am constrained to use at work due to employer "
            "requirements",
        },
        "MULTIPLE_CHATBOT_REASON": {
            1: "I use different chatbots for different tasks, depending on what the "
            "chatbot is good at.",
            2: "One chatbot is for work use, and the other is for personal use.",
            3: "I switch between chatbots when I hit usage limits.",
            4: "I switch between chatbots when I’m not fully satisfied with a response.",
            5: "I use one chatbot to verify the accuracy of the other’s responses.",
            6: "I don’t have any specific reasons for using two chatbots instead of one.",
            7: "Other",
        },
        "PERSONAL_USE_MOST_USED": {
            1: "Yes, frequently",
            2: "Yes, occasionally",
            3: "No",
        },
        "PRICE_MOST_USED_CHATBOT": {
            1: "$0 per month",
            2: "$1 - 10 per month",
            3: "$10 - 30 per month",
            4: "$30 - 50 per month",
            5: "$50 - 150 per month",
            6: "$150 - 500 per month",
        },
    }
)


# ---------------------------------------------------------------------------
# Sample definitions
# ---------------------------------------------------------------------------

# A respondent is dropped from the regression sample if any of these is blank: the
# answers behind the main specification's regressors (analysis/utils/recode.py
# MAIN_SPECIFICATION; the domain indicators come from PERSONAL_USE_CASES, which the quality
# checks already require).
COVARIATES = [
    "AGE",
    "GENDER",
    "HOUSEHOLD_INCOME",
    "EDUCATION",
    "RACE",
    "HISPANIC",
    "PARTY_ID",
    "HOUSEHOLD_LANGUAGE",
    "MOST_USED_CHATBOT",
    "USED_PAST_MONTH",  # gives the number of chatbots used
    "USE_FREQUENCY",
    "WORK_USE_MOST_USED",  # work_use
    *(f"PAID_USE_{i}" for i in range(1, 6)),  # paid
]


# Usefulness of a domain on a 0 ("Not useful") to 4 ("Extremely useful") scale.
USEFULNESS_0_4 = {label: code - 1 for code, label in USEFULNESS_LABELS.items()}

# The net-impact ratings (CURRENT_NET, FUTURE_NET) scored so that 1 = strongly negative
# ... 5 = strongly positive (the codebook's options run the other way).
NET_SCORE = {label: 6 - code for code, label in NET_LABELS.items()}


# ---------------------------------------------------------------------------
# Reading answers
# ---------------------------------------------------------------------------


def split_select_all(answer, option_texts):
    """Split one select-all answer into the option texts it contains.

    Options can contain commas themselves, so the answer is split by matching whole
    option texts, longest first, rather than by splitting on commas.

    Args:
        answer: The answer: option texts joined by commas, or NaN/blank.
        option_texts: Every option the question has.

    Returns:
        The set of option texts chosen (empty if blank).

    Raises:
        ValueError: If the answer contains text that is not an option.
    """
    if pd.isna(answer) or not str(answer).strip():
        return set()
    text = str(answer).strip()
    longest_first = sorted(option_texts, key=len, reverse=True)
    chosen = set()
    while text:
        label = next(
            (o for o in longest_first if text == o or text.startswith(o + ",")), None
        )
        if label is None:
            raise ValueError(f"{text!r} does not start with an answer option")
        chosen.add(label)
        text = text[len(label) :].removeprefix(",")
    return chosen


def selected(answer, column):
    """The options of a codebook column ticked in one answer, as option numbers.

    Args:
        answer: One answer: option texts joined by commas, or NaN.
        column: The answer's CODEBOOK column.

    Returns:
        The set of option numbers chosen (empty if blank).
    """
    labels = CODEBOOK[column]
    number_of = {label: number for number, label in labels.items()}
    return {number_of[t] for t in split_select_all(answer, labels.values())}


def domains_used(row):
    """The domains (1 to 10) the respondent uses a chatbot for.

    Args:
        row: One respondent.

    Returns:
        The set of domain option numbers; position in DOMAINS is number - 1.
    """
    return {
        n
        for n in selected(row["PERSONAL_USE_CASES"], "PERSONAL_USE_CASES")
        if n <= len(DOMAINS)
    }
