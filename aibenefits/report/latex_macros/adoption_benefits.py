"""Macros for the numbers the text quotes on adoption and effects: time spent, household
activities, breadth, positive and negative effects, who pays, usefulness and the national scale.

Reads outputs/results/adoption_benefits/:
    run_activity_use.py      time_spent_crosstab, activity_adoption, activity_cooccurrence,
                             activity_usefulness and numbers_activity_use
    run_effects.py           positive_effects, negative_effects, national_positive_effects,
                             national_activity_usefulness and numbers_effects
"""

from aibenefits.analysis.utils.recode import (
    BENEFIT_KEYS,
    DOMAIN_KEYS,
    DOMAIN_LABELS,
    HARM_KEYS,
)
from aibenefits.report.utils import io, latex
from aibenefits.sample.codebook import DOMAINS

SECTION = "adoption_benefits"
# Each domain's codebook stem as part of a macro name, by domain key (FINANCES -> Finances)
DOMAIN_NAMES = {
    key: latex.camel(DOMAINS[number - 1]) for number, key in DOMAIN_KEYS.items()
}
# Each positive effect as part of a macro name, by key (saved_time -> SavedTime)
EFFECT_NAMES = {key: latex.camel(key) for key in BENEFIT_KEYS.values()}
# Each negative effect as part of a macro name, by key (incorrect_info -> IncorrectInfo)
NEGATIVE_EFFECT_NAMES = {key: latex.camel(key) for key in HARM_KEYS.values()}
# Categories whose adoption the text also quotes as a whole percentage
ROUNDED_ADOPTION = ["hobbies", "shopping_travel", "administrative"]
# Pairs of categories whose lift the text quotes: (name, i, j), i and j their option numbers
QUOTED_LIFTS = [
    ("RelationshipsEmotional", 4, 3),
    ("AdministrativeJobSearch", 10, 7),
    ("AdministrativeFinances", 7, 6),
]
# Positive effects whose share the text also quotes as a whole percentage
ROUNDED_EFFECTS = ["saved_time", "saved_money"]
# Negative effects whose share the text also quotes as a whole percentage
ROUNDED_NEGATIVE_EFFECTS = ["incorrect_info", "regret"]
# Positive effects whose US adults the text also quotes in whole millions
ROUNDED_ADULTS = ["saved_time", "saved_money"]
# ... and as a lower bound in tens of millions ("more than 50 million")
FLOORED_ADULTS = ["saved_money"]


# ---------------------------------------------------------------- adoption
def time_spent():
    """Frequency of use and weekly time spent (fig03_time_spent)."""
    crosstab = io.load(SECTION, "time_spent_crosstab")
    numbers = io.numbers(SECTION, "activity_use")
    return "Time spent (fig03_time_spent)", [
        (
            "AdoptionMultipleDayShare",
            latex.text_number(
                io.cell(
                    crosstab,
                    "row_share_pct",
                    frequency="Multiple times a day",
                    time_number=1,
                ),
                0,
            ),
            "use chatbots multiple times a day (%)",
        ),
        (
            "AdoptionAtMostOneHour",
            latex.text_number(numbers["at_most_one_hour_pct"], 1),
            "spend at most one hour a week (%)",
        ),
        (
            "AdoptionAtMostOneHourRounded",
            latex.text_number(numbers["at_most_one_hour_pct"], 0),
            "the same, rounded",
        ),
        (
            "AdoptionFivePlusHours",
            latex.text_number(numbers["five_hours_plus_pct"], 1),
            "spend five hours a week or more (%)",
        ),
        (
            "AdoptionOverTwentyHours",
            latex.text_number(
                io.cell(
                    crosstab, "row_pct", frequency="All respondents", time_number=8
                ),
                1,
            ),
            "spend more than 20 hours a week (%)",
        ),
        (
            "AdoptionDailyAtMostOneHour",
            latex.text_number(numbers["daily_at_most_one_hour_pct"], 0),
            "of those using chatbots at least daily, spend at most one hour a week (%)",
        ),
    ]


def household_activities():
    """Adoption of each household activity category and their co-occurrence."""
    adoption = io.load(SECTION, "activity_adoption")
    cooccurrence = io.load(SECTION, "activity_cooccurrence")
    numbers = io.numbers(SECTION, "activity_use")
    rows = [
        (
            "AdoptionActivityN",
            latex.text_count(io.cell(adoption, "n", key="schoolwork")),
            "respondents in the adoption shares",
        )
    ]
    for key, label in DOMAIN_LABELS.items():
        share = io.cell(adoption, "share_pct", key=key)
        rows.append(
            (
                f"AdoptionShare{DOMAIN_NAMES[key]}",
                latex.text_number(share, 1),
                f"adoption: {label} (%)",
            )
        )
        if key in ROUNDED_ADOPTION:
            rows.append(
                (
                    f"AdoptionShare{DOMAIN_NAMES[key]}Rounded",
                    latex.text_number(share, 0),
                    "the same, rounded",
                )
            )
    rows += [
        (
            "AdoptionMinShareFloor",
            latex.text_floor(numbers["min_adoption_pct"]),
            "adoption of the least used category, rounded down (%: 'at least')",
        ),
        (
            "AdoptionMinNonuseFloor",
            latex.text_floor(numbers["min_nonadoption_pct"]),
            "non-users of the most used category, rounded down (%: every category's non-users are 'at least' this)",
        ),
    ]
    rows += [
        (
            f"AdoptionLift{name}",
            latex.text_number(io.cell(cooccurrence, "lift", i=i, j=j)),
            f"lift of categories {i} and {j} (joint use over independence)",
        )
        for name, i, j in QUOTED_LIFTS
    ]
    return (
        "Household activities (fig04_activity_adoption, fig05_activity_cooccurrence)",
        rows,
    )


def breadth():
    """The number of categories used, and its rank correlations with frequency and time."""
    numbers = io.numbers(SECTION, "activity_use")
    return "Breadth (fig06_breadth)", [
        (
            "AdoptionBreadthMedian",
            latex.text_count(numbers["breadth_median"]),
            "median number of categories used",
        ),
        (
            "AdoptionBreadthTwoPlus",
            latex.text_number(numbers["breadth_two_plus_pct"], 0),
            "use two or more categories (%)",
        ),
        (
            "AdoptionBreadthFivePlus",
            latex.text_number(numbers["breadth_five_plus_pct"], 0),
            "use five or more categories (%)",
        ),
        (
            "AdoptionRhoBreadthFrequency",
            latex.text_number(numbers["rho_breadth_frequency"]),
            "Spearman rho, breadth and usage frequency",
        ),
        (
            "AdoptionRhoBreadthTime",
            latex.text_number(numbers["rho_breadth_time"]),
            "Spearman rho, breadth and weekly time",
        ),
        (
            "AdoptionPartialRhoBreadthTime",
            latex.text_number(numbers["partial_rho_breadth_time"]),
            "Spearman rho, breadth and weekly time given frequency (partial)",
        ),
    ]


# ---------------------------------------------------------------- benefits
def positive_effects():
    """The eight positive effects (fig07_positive_effects)."""
    effects = io.load(SECTION, "positive_effects")
    national = io.load(SECTION, "national_positive_effects")
    numbers = io.numbers(SECTION, "effects")
    any_effect = {
        column: io.cell(national, column, label="At least one positive effect")
        for column in ("k", "share_pct")
    }
    rows = [
        (
            "AdoptionPositiveEffectsN",
            latex.text_count(io.cell(effects, "n", key="saved_time")),
            "respondents with a valid positive-effects answer",
        ),
        (
            "AdoptionPositiveEffectsMissingN",
            latex.text_count(io.cell(effects, "n_missing", key="saved_time")),
            "set aside: ticked a positive effect and 'None of these'",
        ),
        (
            "AdoptionAnyPositiveEffect",
            latex.text_number(any_effect["share_pct"], 1),
            "at least one positive effect (%)",
        ),
        (
            "AdoptionAnyPositiveEffectN",
            latex.text_count(any_effect["k"]),
            "respondents with at least one positive effect",
        ),
        (
            "AdoptionMeanPositiveEffects",
            latex.text_number(numbers["mean_effects"], 1),
            "mean number of positive effects",
        ),
        (
            "AdoptionMedianPositiveEffects",
            latex.text_count(numbers["median_effects"]),
            "median number of positive effects",
        ),
    ]
    for key in BENEFIT_KEYS.values():
        share = io.cell(effects, "share_pct", key=key)
        rows.append(
            (
                f"AdoptionEffect{EFFECT_NAMES[key]}",
                latex.text_number(share, 1),
                f"{io.cell(effects, 'label', key=key)} (%)",
            )
        )
        if key in ROUNDED_EFFECTS:
            rows.append(
                (
                    f"AdoptionEffect{EFFECT_NAMES[key]}Rounded",
                    latex.text_number(share, 0),
                    "the same, rounded",
                )
            )
    rows += [
        (
            "AdoptionResources",
            latex.text_number(numbers["resources_pct"], 1),
            "saved time or money (%)",
        ),
        (
            "AdoptionBeyondResources",
            latex.text_number(numbers["beyond_resources_pct"], 1),
            "at least one positive effect besides saving time or money (%)",
        ),
        (
            "AdoptionResourcesAndBeyond",
            latex.text_number(numbers["resources_and_beyond_pct"], 1),
            "both (%)",
        ),
    ]
    return "Positive effects (fig07_positive_effects)", rows


def negative_effects():
    """The eleven negative effects (fig00_headline, panel A)."""
    effects = io.load(SECTION, "negative_effects")
    rows = [
        (
            "AdoptionNegativeEffectsN",
            latex.text_count(io.cell(effects, "n", key="incorrect_info")),
            "respondents with a valid negative-effects answer",
        )
    ]
    for key in HARM_KEYS.values():
        share = io.cell(effects, "share_pct", key=key)
        rows.append(
            (
                f"AdoptionNegativeEffect{NEGATIVE_EFFECT_NAMES[key]}",
                latex.text_number(share, 1),
                f"{io.cell(effects, 'label', key=key)} (%)",
            )
        )
        if key in ROUNDED_NEGATIVE_EFFECTS:
            rows.append(
                (
                    f"AdoptionNegativeEffect{NEGATIVE_EFFECT_NAMES[key]}Rounded",
                    latex.text_number(share, 0),
                    "the same, rounded",
                )
            )
    return "Negative effects (fig00_headline)", rows


def who_pays():
    """Free tiers, paid access and saving money."""
    numbers = io.numbers(SECTION, "effects")
    return "Who pays", [
        (
            "AdoptionFreeTier",
            latex.text_number(numbers["free_tier_pct"], 1),
            "use a free tier of the most-used chatbot (% of valid answers)",
        ),
        (
            "AdoptionFreeTierSavedMoney",
            latex.text_number(numbers["free_tier_saved_money_pct"], 1),
            "free-tier users who saved money (%)",
        ),
        (
            "AdoptionPaidSavedMoney",
            latex.text_number(numbers["paid_saved_money_pct"], 1),
            "users whose most-used chatbot someone pays for who saved money (%)",
        ),
        (
            "AdoptionSavedMoneyGap",
            latex.text_number(numbers["saved_money_gap_pp"], 0),
            "paid minus free tier, saved money (percentage points)",
        ),
        (
            "AdoptionNonPayer",
            latex.text_number(numbers["non_payer_pct"], 1),
            "pay $0 a month for the most-used chatbot (%)",
        ),
        (
            "AdoptionNonPayerRounded",
            latex.text_number(numbers["non_payer_pct"], 0),
            "the same, rounded",
        ),
        (
            "AdoptionNonPayerEffectsShare",
            latex.text_number(numbers["non_payer_effects_share_pct"], 1),
            "non-payers' share of all positive effects reported (%)",
        ),
        (
            "AdoptionNonPayerEffectsShareRounded",
            latex.text_number(numbers["non_payer_effects_share_pct"], 0),
            "the same, rounded",
        ),
    ]


def usefulness():
    """Usefulness of the chatbot in each category (fig08_adoption_and_usefulness)."""
    by_activity = io.load(SECTION, "activity_usefulness")
    national = io.load(SECTION, "national_activity_usefulness")
    activity_numbers = io.numbers(SECTION, "activity_use")
    rows = [
        (
            "AdoptionModeratelyUsefulAny",
            latex.text_number(activity_numbers["moderately_useful_any_pct"], 1),
            "at least moderately useful for at least one category (%)",
        ),
        (
            "AdoptionModeratelyUsefulAnyN",
            latex.text_count(activity_numbers["moderately_useful_any_n"]),
            "respondents",
        ),
        (
            "AdoptionModeratelyUsefulBaseN",
            latex.text_count(activity_numbers["moderately_useful_base_n"]),
            "respondents in the denominator",
        ),
        (
            "AdoptionVeryUsefulAny",
            latex.text_number(io.cell(national, "share_pct", group="summary"), 1),
            "very or extremely useful for at least one category (%)",
        ),
    ]
    for key, label in DOMAIN_LABELS.items():
        rows += [
            (
                f"AdoptionVeryUseful{DOMAIN_NAMES[key]}",
                latex.text_number(
                    io.cell(by_activity, "share_pct", key=key, series="very_useful"), 1
                ),
                f"very or extremely useful, of the category's users: {label} (%)",
            ),
            (
                f"AdoptionUseVeryUseful{DOMAIN_NAMES[key]}",
                latex.text_number(io.cell(national, "share_pct", key=key), 1),
                f"use the category and find it very or extremely useful, of all respondents: {label} (%)",
            ),
        ]
    return "Usefulness (fig08_adoption_and_usefulness)", rows


def national_scale():
    """US adults and global users (fig09a_national_positive_effects)."""
    national = io.load(SECTION, "national_positive_effects")
    numbers = io.numbers(SECTION, "effects")
    rows = [
        (
            "AdoptionUsUsers",
            latex.text_number(io.cell(national, "us_users_m", group="summary"), 0),
            "US adult chatbot users (millions): adults times the adoption rate",
        )
    ]
    for key in BENEFIT_KEYS.values():
        adults = io.cell(national, "adults_m", key=key)
        rows.append(
            (
                f"AdoptionAdults{EFFECT_NAMES[key]}",
                latex.text_number(adults, 1),
                f"US adults: {io.cell(national, 'label', key=key)} (millions)",
            )
        )
        if key in ROUNDED_ADULTS:
            rows.append(
                (
                    f"AdoptionAdults{EFFECT_NAMES[key]}Rounded",
                    latex.text_number(adults, 0),
                    "the same, rounded",
                )
            )
        if key in FLOORED_ADULTS:
            rows.append(
                (
                    f"AdoptionAdults{EFFECT_NAMES[key]}Floor",
                    latex.text_floor(adults, 10),
                    "the same, rounded down to tens of millions (for 'more than x million')",
                )
            )
    rows.append(
        (
            "AdoptionGlobalUsersAnyEffect",
            latex.text_number(numbers["global_users_any_effect_m"], 0),
            "global users with at least one positive effect (millions)",
        )
    )
    return (
        "National scale (fig09a_national_positive_effects, fig09b_national_adoption_and_usefulness)",
        rows,
    )


BLOCKS = [
    time_spent,
    household_activities,
    breadth,
    positive_effects,
    negative_effects,
    who_pays,
    usefulness,
    national_scale,
]


def main():
    """Write outputs/latex_macros/adoption_benefits/numbers.tex."""
    io.build_macros(BLOCKS, SECTION)


if __name__ == "__main__":
    main()
