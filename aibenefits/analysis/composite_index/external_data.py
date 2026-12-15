"""The composite_index external inputs: data that do not come from our survey.

The GDP-B November 2026 export (gdpb_november) and the crosswalk to its Prolific IDs (with_prolific_pid), the
LifeVal willingness to pay for AI help by activity (LIFEVAL, lifeval_weights), and the
benchmarks the effects are reweighted to (US chatbot users by usage frequency and age).
"""

import numpy as np
import pandas as pd

from aibenefits.analysis.utils.recode import DOMAIN_KEYS, dummies

# ----------------------------------------------------------------- GDP-B
# The November 2026 wave, as exported by the GDP-B team (crossover_nov2026_wta_demographics_usage.xlsx,
# sheet "data"): one row per respondent on our Prolific ID list who is in GDP-B's cleaned November
# samples, already screened (non-users out, Prolific bot check, attention check, fictitious product)
# and coded as in GDP-B Table 4. 908 new and 260 recontacted respondents.
GDPB_SHEET = "data"
GDPB_RACE = {
    "White": "white",
    "Black": "black",
    "Asian": "asian",
    "Hispanic": "hispanic",
    "Other": "other",
    "Multiracial": "multi",
}
# GDP-B Table 4 use cases: our name -> the export's column
TASKS = {
    "task_writing": "writing",
    "task_guidance": "guidance",
    "task_technical": "technical",
    "task_multimedia": "multimedia",
    "task_info": "seeking",
    "task_selfexpr": "selfexp",
}


def gdpb_november(path, sheet=GDPB_SHEET):
    """One row per GDP-B respondent: the price offered, the decision, the covariates.

    Usage frequency is asked on four levels in November (once or twice, at least monthly,
    weekly, daily). GDP-B Table 4 uses the March three-point scale (rarely, occasionally,
    regularly); we use the GDP-B team's harmonization, usagefreq_h: 1 once or twice, 2 monthly
    or weekly, 3 daily.

    Args:
        path: The GDP-B November export (.xlsx).
        sheet: Its sheet with the respondents.

    Returns:
        pid, sample (new or recontact), price, ln_price, accept and the GDP-B Table 4
        covariates. The export is already screened, so every row is kept.

    Raises:
        ValueError: If a race category is not one of GDPB_RACE.
        AssertionError: If the race indicators disagree with the export's own.
    """
    g = pd.read_excel(path, sheet_name=sheet)
    out = pd.DataFrame({"pid": g["PROLIFIC_PID"].astype(str).str.strip()})
    out["sample"] = g["sample"]
    out["price"] = g["wta_offer"].astype(float)  # one randomized offer per respondent
    out["ln_price"] = np.log(out["price"])
    out["accept"] = g["wta_accept"].astype(float)  # 1 = gives up access for the offer

    out["age"] = g["age"].astype(float)
    for column in ["female", "college", "income", "nonurban"]:
        out[column] = g[column].astype(float)
    unknown = sorted(set(g["race_cat"].dropna()) - set(GDPB_RACE))
    if unknown:
        raise ValueError(f"unknown GDP-B race categories: {unknown}")
    race = g["race_cat"].map(GDPB_RACE)
    for name, values in dummies(
        race, ["white", "black", "asian", "hispanic", "other", "multi"], "race"
    ).items():
        out[name] = values
    for ours, theirs in [
        ("black", "black"),
        ("asian", "asian"),
        ("hispanic", "hispanic"),
        ("other", "other"),
        ("multi", "multiracial"),
    ]:
        assert (out[f"race={ours}"] == g[theirs]).all(), (
            f"race={ours} disagrees with the export"
        )

    out["usage_freq"] = g["usagefreq_h"].astype(float)
    out["n_products"] = g["nprod"].astype(float)
    out["work_use"] = g["workuse"].astype(float)
    out["paid_sub"] = g["paidsub"].astype(float)
    for ours, theirs in TASKS.items():
        out[ours] = g[theirs].astype(float)
    return out


def with_prolific_pid(df, crosswalk_path):
    """Add PROLIFIC_PID to the regression sample from the crosswalk, keeping its row order.

    Args:
        df: Respondents, with respondent_id.
        crosswalk_path: The crosswalk (PROLIFIC_PID, respondent_id).

    Returns:
        df with a PROLIFIC_PID column.

    Raises:
        SystemExit: If the crosswalk has no PROLIFIC_PID for some respondents.
    """
    crosswalk = pd.read_csv(crosswalk_path, dtype=str)[
        ["respondent_id", "PROLIFIC_PID"]
    ]
    merged = df.merge(crosswalk, on="respondent_id", how="left", validate="one_to_one")
    if merged["PROLIFIC_PID"].isna().any():
        raise SystemExit(f"{crosswalk_path} has no PROLIFIC_PID for some respondents")
    return merged


# ----------------------------------------------------------------- LifeVal
# Willingness to pay for AI help by activity
# LifeVal Table 1 (Yang et al. 2026, p. 16) and the "full" crosswalk to our categories.
# Tier-1 category: (annual WTP per respondent in US$, {sample Tier-3 activity: domain key}).
# Each Tier-1 WTP is split equally across its sample activities.
LIFEVAL = {
    "Household activities and services": (
        1811.7,
        {
            "Financial management": "finances",
            "Using home maint/repair/decor/construction svcs": "household",
            "Exterior repair, improvements, & decoration": "household",
        },
    ),
    "Caring for and helping others": (
        1289.4,
        {
            "Home schooling of children": "household",
            "Looking after adult (as a primary activity)": "household",
            "Activities related to child's education, n.e.c.": "household",
        },
    ),
    "Personal care": (
        856.3,
        {
            "Activities rel. to purchasing/selling real estate": None,
            "Using health and care services outside the home": "physical_health",
            "Banking": "finances",
        },
    ),
    "Education": (
        653.7,
        {
            "Research/homework for class for degree, certification, or licensure": "schoolwork",
            "Research/homework n.e.c.": "schoolwork",
            "Taking class for degree, certification, or licensure": "schoolwork",
        },
    ),
    "Volunteer activities": (
        385.5,
        {
            "Volunteer - Computer use": None,
            "Volunteer - Teaching, leading, counseling, mentoring": None,
            "Volunteer - Telephone calls (except hotline counseling)": None,
        },
    ),
    "Consumer purchases": (
        266.9,
        {
            "Shopping, except groceries, food and gas": "shopping_travel",
            "Grocery shopping": "shopping_travel",
            "Comparison shopping": "shopping_travel",
        },
    ),
    "Socializing, relaxing and leisure": (
        282.3,
        {
            "Writing for personal interest": "hobbies",
            "Hobbies, except arts & crafts and collecting": "hobbies",
            "Arts and crafts as a hobby": "hobbies",
        },
    ),
    "Telephone calls": (
        233.8,
        {
            "Telephone calls to/from professional or personal care svcs providers": None,
            "Telephone calls to/from salespeople": None,
            "Telephone calls to/from household services providers": None,
        },
    ),
    "Professional and personal care services": (
        159.6,
        {"Job search activities": "job_search", "Job interviewing": "job_search"},
    ),
    "Government services and civic obligations": (
        158.7,
        {
            "Obtaining licenses & paying fines, fees, taxes": "administrative",
            "Using social services": "administrative",
            "Civic obligations & participation": "administrative",
        },
    ),
    "Sports, exercise and recreation": (
        135.7,
        {
            "Weightlifting/strength training": "physical_health",
            "Working out, unspecified": "physical_health",
            "Playing baseball": "physical_health",
        },
    ),
    "Traveling": (
        104.2,
        {
            "Traveling": "shopping_travel",
            "Travel as a form of entertainment": "shopping_travel",
        },
    ),
    "Eating and drinking": (13.2, {"Eating and drinking": None}),
    "Religious and spiritual activities": (
        9.3,
        {"Religious education activities": None},
    ),
}


def lifeval_weights():
    """The LifeVal willingness-to-pay weights of the household activity categories.

    Domains with no LifeVal counterpart (relationships, emotional health) get the mean of
    the matched ones.

    Returns:
        A Series of weights with mean 1, by domain key.

    Raises:
        AssertionError: If the mapped willingness to pay does not total $5,433.
    """
    wtp = pd.Series(0.0, index=list(DOMAIN_KEYS.values()))
    for category_wtp, activities in LIFEVAL.values():
        for key in activities.values():
            if key is not None:
                wtp[key] += category_wtp / len(activities)
    assert np.isclose(wtp.sum(), 5433.07, atol=0.01), (
        "LifeVal WTP mapped to our categories should total $5,433"
    )
    weights = wtp.copy()
    weights[wtp == 0] = wtp[wtp > 0].mean()
    return weights / weights.mean()


# ----------------------------------------------------------------- reweighting benchmarks
# US chatbot users by usage frequency and age (the number of users: utils/population.py)
# Pew CHATFREQ among chatbot users (%): almost constantly 8 + several times a day 25.
FREQUENCY_TARGET = {
    "Several times a day or more": 8 + 25,
    "About once a day": 16,
    "Several times a week": 20,
    "Once a week or less": 31,
}
PEW_USE_BY_AGE = {"18-29": 66, "30-49": 61, "50-64": 42, "65+": 23}
# ACS 2024 1-year, table S0101, US adults by age: (age group, our age bin, Pew age group, adults)
ACS_2024 = [
    ("18 to 24", "18--24", "18-29", 31270959),
    ("25 to 29", "25--34", "18-29", 22323951),
    ("30 to 34", "25--34", "30-49", 23874454),
    ("35 to 39", "35--44", "30-49", 23255856),
    ("40 to 44", "35--44", "30-49", 22701029),
    ("45 to 49", "45--54", "30-49", 20348201),
    ("50 to 54", "45--54", "50-64", 20474684),
    ("55 to 59", "55--64", "50-64", 19958796),
    ("60 to 64", "55--64", "50-64", 21728465),
    ("65 to 69", "65+", "65+", 19356883),
    ("70 to 74", "65+", "65+", 16228208),
    ("75 to 79", "65+", "65+", 11962541),
    ("80 to 84", "65+", "65+", 7354498),
    ("85 and over", "65+", "65+", 6343153),
]


def age_target():
    """The age distribution of US chatbot users: Pew use rate by age times ACS adults.

    Returns:
        A Series of shares (%), by our age bin.

    Raises:
        AssertionError: If the ACS adults do not total the 2024 count.
    """
    assert sum(adults for *_, adults in ACS_2024) == 267181678, "ACS 2024 adults 18+"
    users = {}
    for _, our_bin, pew_group, adults in ACS_2024:
        users[our_bin] = (
            users.get(our_bin, 0.0) + adults * PEW_USE_BY_AGE[pew_group] / 100
        )
    return pd.Series(users) / sum(users.values()) * 100
