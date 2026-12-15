"""Macros for the numbers the text quotes on chatbot use for emotional and mental health (EMH).

Reads outputs/results/mental_health/ (run_mental_health.py):
    emh_predictors/           descriptives_by_emh_use, logreg_model_3, logreg_tests
    substitutes/              frequency, mcnemar, paired_emh_vs_other
    benefit_harm_predictors/  descriptives_by_outcome, logreg_model_3, logreg_tests
    benefit_harm_coupling/    frequency, frequency_emh_users, combination, combination_emh_users, fisher,
                              logreg_added_adj_n_nonemh_effects
    numbers_mental_health
"""

from aibenefits.analysis.mental_health.data import EMH_COLS, EMH_USE_COL
from aibenefits.analysis.utils.recode import DOMAIN_KEYS, SUBSTITUTE_KEYS
from aibenefits.report.utils import io, latex
from aibenefits.sample.codebook import DOMAINS, SUBSTITUTES_LABELS

SECTION = "mental_health"
# Each domain's codebook stem, by domain key: macro names use it (SHOPPING_TRIP_PLANNING -> ShoppingTripPlanning)
DOMAIN_STEMS = {key: DOMAINS[number - 1] for number, key in DOMAIN_KEYS.items()}
# Each substitute option's label in the CSVs, by key
SUBSTITUTES = {
    key: SUBSTITUTES_LABELS[number] for number, key in SUBSTITUTE_KEYS.items()
}
# The EMH effects, as parts of macro names: {column: name}, and (column, name) in EMH_COLS order
EFFECT_NAMES = {
    "benefit_less_anxiety": "LessAnxiety",
    "benefit_less_isolated": "LessIsolated",
    "benefit_more_control": "MoreControl",
    "harm_dependent": "Dependent",
    "harm_felt_worse": "FeltWorse",
}
EFFECTS = [(column, EFFECT_NAMES[column]) for column in EMH_COLS]
# Odds ratios of EMH use quoted from model (3): (name, term)
USE_TERMS = [
    ("IncomeMiddle", "income=50-99k"),
    ("IncomeHigh", "income=100k+"),
    ("Claude", "chatbot=Claude"),
    ("Gemini", "chatbot=Gemini"),
    ("MultipleDay", "frequency=Multiple times a day"),
    ("Relationships", "use_relationships"),
    ("PhysicalHealth", "use_physical_health"),
    ("JobSearch", "use_job_search"),
    ("Finances", "use_finances"),
    ("Shopping", "use_shopping_travel"),
]
# Joint tests of EMH use quoted: (name, covariate)
USE_TESTS = [
    ("Income", "income"),
    ("Chatbot", "chatbot"),
    ("Frequency", "frequency"),
    ("Categories", "categories"),
]
# Odds ratios of each EMH effect quoted from model (3): (effect column, name, term)
EFFECT_TERMS = [
    *[(column, "EmhUse", EMH_USE_COL) for column, _ in EFFECTS],
    ("harm_dependent", "AgeFiftyFivePlus", "age=55+"),
    ("harm_felt_worse", "AgeFiftyFivePlus", "age=55+"),
    ("benefit_less_anxiety", "Male", "gender=Male"),
    *[
        (column, "MultipleDay", "frequency=Multiple times a day")
        for column, _ in EFFECTS[:3]
    ],
    ("benefit_less_anxiety", "WorkUse", "work_use"),
    ("harm_dependent", "Paid", "paid"),
    *[(column, "Relationships", "use_relationships") for column, _ in EFFECTS[:3]],
]
# Joint tests of each EMH effect quoted: (effect column, name, covariate)
EFFECT_TESTS = [
    *[(column, "EmhUse", EMH_USE_COL) for column, _ in EFFECTS],
    ("harm_dependent", "Age", "age"),
    ("harm_felt_worse", "Age", "age"),
    ("benefit_less_anxiety", "Gender", "gender"),
    *[(column, "Frequency", "frequency") for column, _ in EFFECTS[:3]],
    ("benefit_less_anxiety", "WorkUse", "work_use"),
    ("harm_dependent", "Paid", "paid"),
]
# Substitute pairs quoted with their McNemar q: (option a, option b)
SUBSTITUTE_PAIRS = [
    ("own_effort", "unpaid_help"),
    ("own_effort", "free_resources"),
    ("own_effort", "professional"),
    ("own_effort", "paid_product"),
    ("professional", "unpaid_help"),
    ("professional", "paid_product"),
]
# EMH vs another category quoted: (option, domain key)
PAIRED = [
    ("own_effort", "shopping_travel"),
    ("own_effort", "hobbies"),
    ("professional", "physical_health"),
    ("professional", "relationships"),
    ("professional", "shopping_travel"),
    ("professional", "hobbies"),
]
# Benefit -> harm odds ratios quoted (adjusted for the number of non-EMH effects), and the
# Fisher's exact tests quoted: (benefit column, harm column)
COUPLED = [
    ("benefit_less_isolated", "harm_dependent"),
    ("benefit_less_isolated", "harm_felt_worse"),
    ("benefit_more_control", "harm_felt_worse"),
    ("benefit_less_anxiety", "harm_dependent"),
    ("benefit_more_control", "harm_dependent"),
]
FISHER = [
    ("benefit_less_anxiety", "harm_dependent"),
    ("benefit_more_control", "harm_dependent"),
]


def odds_ratio_rows(table, name, description, **where):
    """An odds ratio and its 95% interval as two macros.

    Args:
        table: A logistic regression CSV (estimate, ci_lo, ci_hi).
        name: The macro name, without the OR or CI suffix.
        description: What the odds ratio is.
        **where: {column: value} that pick the row.

    Returns:
        Two (macro name, value, description) rows.
    """
    row = io.row(table, **where)
    return io.interval_rows(
        name, "OR", row["estimate"], row["ci_lo"], row["ci_hi"], f"{description} (aOR)"
    )


# ---------------------------------------------------------------- who uses chatbots for EMH
def users():
    """EMH users versus non-users: counts, odds ratios of EMH use (model 3) and joint tests."""
    numbers = io.numbers(SECTION, "mental_health")
    model = io.load(SECTION, "emh_predictors/logreg_model_3")
    tests = io.load(SECTION, "emh_predictors/logreg_tests")
    descriptives = io.load(
        SECTION, "emh_predictors/descriptives_by_emh_use", dtype={"level": str}
    )
    rows = [
        (
            "EmhUsersN",
            latex.text_count(numbers["emh_users_n"]),
            "EMH users, core sample",
        ),
        (
            "EmhUsersShare",
            latex.text_number(numbers["emh_users_pct"], 1),
            'EMH users, share of the core sample (%); "nearly 30%" in the discussion',
        ),
        (
            "EmhUsersRegressionN",
            latex.text_count(numbers["emh_users_regression_n"]),
            "EMH users, regression sample",
        ),
    ]
    for name, covariate in USE_TESTS:
        rows.append(
            (
                f"EmhUseQ{name}",
                latex.text_p(io.cell(tests, "q", test=covariate), "q"),
                f"EMH use: {covariate}, joint Wald test, BH q-value",
            )
        )
    for name, term in USE_TERMS:
        rows += odds_ratio_rows(
            model, f"EmhUse{name}", f"EMH use: {term}, model (3)", term=term
        )
    rows.append(
        (
            "EmhUseShoppingUnadjustedDiff",
            latex.text_signed(
                io.cell(
                    descriptives,
                    "diff_from_ref_pp",
                    variable="use_shopping_travel",
                    level="1",
                )
            ),
            "EMH-use rate, shopping and trip planning users minus non-users, unadjusted (pp)",
        )
    )
    return "EMH users versus non-EMH users", rows


# ---------------------------------------------------------------- substitution
def substitution():
    """What EMH users did before chatbots, and EMH against their other categories."""
    numbers = io.numbers(SECTION, "mental_health")
    frequency = io.load(SECTION, "substitutes/frequency")
    pairs = io.load(SECTION, "substitutes/mcnemar")
    paired = io.load(SECTION, "substitutes/paired_emh_vs_other")
    rows = [
        (
            "EmhSubstituteN",
            latex.text_count(frequency["n"].iloc[0]),
            "EMH users with a valid substitution answer",
        )
    ]
    for key, label in SUBSTITUTES.items():
        rows += [
            (
                f"EmhSubstitute{latex.camel(key)}N",
                latex.text_count(io.cell(frequency, "count", option=label)),
                f"EMH users who selected: {label}",
            ),
            (
                f"EmhSubstitute{latex.camel(key)}Share",
                latex.text_number(io.cell(frequency, "pct", option=label), 1),
                "their share (%)",
            ),
        ]
    for a, b in SUBSTITUTE_PAIRS:
        first, second = SUBSTITUTES[a], SUBSTITUTES[b]
        swapped = pairs[(pairs["option_a"] == second) & (pairs["option_b"] == first)]
        q = (
            io.cell(swapped, "q")
            if len(swapped)
            else io.cell(pairs, "q", option_a=first, option_b=second)
        )
        rows.append(
            (
                f"EmhSubstituteQ{latex.camel(a)}{latex.camel(b)}",
                latex.text_p(q, "q"),
                f"{a} vs {b}: exact McNemar, BH q-value",
            )
        )
    for option, domain in PAIRED:
        name = f"EmhVs{latex.camel(DOMAIN_STEMS[domain])}{latex.camel(option)}"
        where = {"option": SUBSTITUTES[option], "domain": domain}
        rows += [
            (
                f"{name}Diff",
                latex.text_signed(io.cell(paired, "diff_pp", **where)),
                f"{option}: selected for EMH minus for {domain}, within EMH users (pp)",
            ),
            (
                f"{name}Q",
                latex.text_p(io.cell(paired, "q", **where), "q"),
                "exact McNemar, BH q-value",
            ),
        ]
    rows += [
        (
            "EmhNewActivityMoreOftenN",
            latex.text_count(numbers["new_activity_more_often_n"]),
            "other categories for which EMH is more often a new activity",
        ),
        (
            "EmhNewActivityCategoriesN",
            latex.text_count(numbers["new_activity_categories_n"]),
            "other categories compared",
        ),
        (
            "EmhNewActivitySignificantN",
            latex.text_count(numbers["new_activity_significant_n"]),
            "of those differences, q < 0.05",
        ),
    ]
    return "EMH substitution patterns", rows


# ---------------------------------------------------------------- predictors of EMH effects
def predictors():
    """Who reports each EMH effect: model sizes, odds ratios (model 3) and joint tests."""
    model = io.load(SECTION, "benefit_harm_predictors/logreg_model_3")
    tests = io.load(SECTION, "benefit_harm_predictors/logreg_tests")
    dependent = model[model["emh_outcome"] == "harm_dependent"]
    rows = [
        (
            "EmhDependentSetAsideN",
            latex.text_count(dependent["n_set_aside"].iloc[0]),
            "respondents set aside for separation in the emotionally dependent model (other gender)",
        ),
        (
            "EmhDependentModelN",
            latex.text_count(dependent["n"].iloc[0]),
            "the emotionally dependent model's n",
        ),
    ]
    for column, name, covariate in EFFECT_TESTS:
        rows.append(
            (
                f"Emh{EFFECT_NAMES[column]}Q{name}",
                latex.text_p(
                    io.cell(tests, "q", emh_outcome=column, test=covariate), "q"
                ),
                f"{column}: {covariate}, joint Wald test, BH q-value",
            )
        )
    for column, name, term in EFFECT_TERMS:
        rows += odds_ratio_rows(
            model,
            f"Emh{EFFECT_NAMES[column]}{name}",
            f"{column}: {term}, model (3)",
            emh_outcome=column,
            term=term,
        )
    return "Predictors of EMH effects", rows


# ---------------------------------------------------------------- co-occurrence
def cooccurrence():
    """How often each EMH effect is reported, and how benefits and negative effects co-occur."""
    numbers = io.numbers(SECTION, "mental_health")
    frequency = io.load(SECTION, "benefit_harm_coupling/frequency")
    combination = io.load(SECTION, "benefit_harm_coupling/combination")
    frequency_emh = io.load(SECTION, "benefit_harm_coupling/frequency_emh_users")
    combination_emh = io.load(SECTION, "benefit_harm_coupling/combination_emh_users")
    fisher = io.load(SECTION, "benefit_harm_coupling/fisher")
    logits = io.load(SECTION, "benefit_harm_coupling/logreg_added_adj_n_nonemh_effects")
    rows = [
        (
            "EmhPositiveValidN",
            latex.text_count(io.cell(frequency, "n", item="benefit_less_anxiety")),
            "valid positive-effects answers, core sample",
        ),
        (
            "EmhNegativeValidN",
            latex.text_count(io.cell(frequency, "n", item="harm_dependent")),
            "valid negative-effects answers, core sample",
        ),
        (
            "EmhBothValidN",
            latex.text_count(io.cell(combination, "n", combination="both")),
            "valid answers to both effects questions",
        ),
        (
            "EmhUsersPositiveValidN",
            latex.text_count(io.cell(frequency_emh, "n", item="benefit_less_anxiety")),
            "EMH users with a valid positive-effects answer, core sample",
        ),
        (
            "EmhUsersNegativeValidN",
            latex.text_count(io.cell(frequency_emh, "n", item="harm_dependent")),
            "EMH users with a valid negative-effects answer, core sample",
        ),
        (
            "EmhUsersBothValidN",
            latex.text_count(io.cell(combination_emh, "n", combination="both")),
            "EMH users with valid answers to both effects questions",
        ),
    ]
    for column, name in EFFECTS:
        rows += [
            (
                f"Emh{name}N",
                latex.text_count(io.cell(frequency, "count", item=column)),
                f"{column}: respondents",
            ),
            (
                f"Emh{name}Share",
                latex.text_number(100 * io.cell(frequency, "share", item=column), 1),
                f"{column}: share of valid answers (%)",
            ),
        ]
    rows += [
        (
            "EmhAnyBenefitN",
            latex.text_count(numbers["any_benefit_n"]),
            "at least one EMH benefit",
        ),
        (
            "EmhAnyBenefitShare",
            latex.text_number(numbers["any_benefit_pct"], 1),
            'its share (%); "nearly 60%" in the discussion',
        ),
        (
            "EmhAnyHarmN",
            latex.text_count(numbers["any_harm_n"]),
            "at least one EMH negative effect",
        ),
        (
            "EmhAnyHarmShare",
            latex.text_number(numbers["any_harm_pct"], 1),
            'its share (%); "over 11%" in the discussion',
        ),
        (
            "EmhBenefitAndHarmN",
            latex.text_count(io.cell(combination, "count", combination="both")),
            "at least one EMH benefit and one EMH negative effect",
        ),
        (
            "EmhBenefitAndHarmShare",
            latex.text_number(
                100 * io.cell(combination, "share", combination="both"), 1
            ),
            'its share (%); "nearly 9%" in the discussion',
        ),
    ]
    # The same among EMH users
    for column, name in EFFECTS:
        rows += [
            (
                f"EmhUsers{name}N",
                latex.text_count(io.cell(frequency_emh, "count", item=column)),
                f"{column}: EMH users",
            ),
            (
                f"EmhUsers{name}Share",
                latex.text_number(
                    100 * io.cell(frequency_emh, "share", item=column), 1
                ),
                f"{column}: share of EMH users' valid answers (%)",
            ),
        ]
    rows += [
        (
            "EmhUsersValidBothAnyBenefitN",
            latex.text_count(numbers["emh_users_valid_both_any_benefit_n"]),
            "EMH users with at least one EMH benefit, valid answers to both questions",
        ),
        (
            "EmhUsersValidBothAnyBenefitShare",
            latex.text_number(numbers["emh_users_valid_both_any_benefit_pct"], 1),
            "its share (%)",
        ),
        (
            "EmhUsersValidBothAnyHarmN",
            latex.text_count(numbers["emh_users_valid_both_any_harm_n"]),
            "EMH users with at least one EMH negative effect, valid answers to both questions",
        ),
        (
            "EmhUsersValidBothAnyHarmShare",
            latex.text_number(numbers["emh_users_valid_both_any_harm_pct"], 1),
            "its share (%)",
        ),
        (
            "EmhUsersBenefitAndHarmN",
            latex.text_count(io.cell(combination_emh, "count", combination="both")),
            "EMH users with at least one EMH benefit and one EMH negative effect",
        ),
        (
            "EmhUsersBenefitAndHarmShare",
            latex.text_number(
                100 * io.cell(combination_emh, "share", combination="both"), 1
            ),
            "its share (%)",
        ),
        (
            "EmhUsersHarmOnlyN",
            latex.text_count(
                io.cell(combination_emh, "count", combination="harm_only")
            ),
            "EMH users with an EMH negative effect and no EMH benefit",
        ),
        (
            "EmhUsersHarmOnlyShare",
            latex.text_number(
                100 * io.cell(combination_emh, "share", combination="harm_only"), 1
            ),
            "its share (%)",
        ),
    ]
    for benefit, harm in COUPLED:
        name = f"EmhCo{EFFECT_NAMES[benefit]}{EFFECT_NAMES[harm]}"
        rows += odds_ratio_rows(
            logits,
            name,
            f"{harm} on {benefit}, adjusted for non-EMH effects",
            harm=harm,
            term=benefit,
        )
        rows.append(
            (
                f"{name}Q",
                latex.text_p(io.cell(logits, "q_joint", harm=harm, term=benefit), "q"),
                "BH q-value",
            )
        )
    for benefit, harm in FISHER:
        rows.append(
            (
                f"EmhFisher{EFFECT_NAMES[benefit]}{EFFECT_NAMES[harm]}Q",
                latex.text_p(io.cell(fisher, "q", benefit=benefit, harm=harm), "q"),
                f"{benefit} x {harm}: Fisher's exact test, BH q-value",
            )
        )
    return "Co-occurrence of EMH benefits and negative effects", rows


# ---------------------------------------------------------------- among EMH users
def among_users():
    """EMH users' benefits and negative effects (abstract and introduction)."""
    numbers = io.numbers(SECTION, "mental_health")
    outcome = io.load(
        SECTION, "benefit_harm_predictors/descriptives_by_outcome", dtype={"level": str}
    )
    rows = [
        (
            f"EmhUsers{name}",
            latex.text_number(
                io.cell(
                    outcome,
                    "percent_outcome",
                    outcome=column,
                    variable=EMH_USE_COL,
                    level="1",
                ),
                0,
            ),
            f"EMH users reporting {column} (%), valid answers",
        )
        for column, name in [
            ("benefit_less_isolated", "LessIsolated"),
            ("harm_dependent", "Dependent"),
        ]
    ]
    return "EMH users' benefits and negative effects", rows + [
        (
            "EmhUsersAnyBenefit",
            latex.text_number(numbers["emh_users_any_benefit_pct"], 0),
            "EMH users reporting at least one EMH benefit (%)",
        ),
        (
            "EmhUsersAnyHarm",
            latex.text_number(numbers["emh_users_any_harm_pct"], 0),
            "EMH users reporting at least one EMH negative effect (%)",
        ),
        (
            "EmhUsersBenefitAndHarm",
            latex.text_number(numbers["emh_users_both_pct"], 0),
            "EMH users reporting at least one of each (%)",
        ),
        (
            "EmhUsersLessIsolatedAndDependent",
            latex.text_number(numbers["emh_users_less_isolated_and_dependent_pct"], 0),
            "EMH users feeling less isolated and emotionally dependent (%)",
        ),
    ]


BLOCKS = [among_users, users, substitution, predictors, cooccurrence]


def main():
    """Write outputs/latex_macros/mental_health/numbers.tex."""
    io.build_macros(BLOCKS, SECTION)


if __name__ == "__main__":
    main()
