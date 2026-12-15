"""Macros for the numbers the text quotes on lapsed users.

Reads outputs/results/lapsed_users/:
    run_who_lapses.py         who_lapses_raw, who_lapses_joint, predictors_of_lapsing_ame and
                              numbers_who_lapses
    run_benefits_harms.py     benefits_harms_items, benefits_harms_counts and numbers_benefits_harms
    run_breadth.py            breadth, breadth_who_lapses and numbers_breadth
    run_sentiment.py          sentiment
    run_consistent_lapsed.py  consistent_vs_all and numbers_consistent_lapsed
    run_group_comparisons.py  group_sizes and numbers_group_comparisons

The sizes of the lapsed samples (lapsed users, lapsed core and lapsed regression samples) are the
samples section's macros.
"""

from aibenefits.report.utils import io, latex

SECTION = "lapsed_users"
# The unadjusted demographics the text quotes: (item in who_lapses_raw.csv, name)
RAW_DEMOGRAPHICS = [
    ("Aged 18-34", "AgeYoung"),
    ("Bachelor's or more", "Bachelors"),
    ("Republican", "Republican"),
    ("Income $100k+", "IncomeHigh"),
    ("Liberal (any)", "Liberal"),
]
# The joint tests the text quotes: (variable in who_lapses_joint.csv, name)
JOINT_TESTS = [
    ("age", "Age"),
    ("education", "Education"),
    ("party", "Party"),
    ("income", "Income"),
]
# The negative effects the text quotes: (item in benefits_harms_items.csv, name)
HARMS = [
    ("Received incorrect information", "IncorrectInfo"),
    ("Spent more time than I intended using it", "MoreTime"),
    ("Felt worse about myself after interacting with it", "FeltWorse"),
]
# The breadth measures the text quotes: (item in breadth.csv, name, kind)
BREADTH = [
    ("Number of chatbots tried (0-5)", "Tried", "mean"),
    ("Tried only one chatbot", "TriedOne", "share"),
    ("Regularly uses a second chatbot", "Second", "share"),
    ("Number of personal-use domains (0-10)", "Categories", "mean"),
    ("Uses chatbot for work", "Work", "share"),
    ("Has used chatbots 1+ year", "Tenure", "share"),
]
# The experience terms of the who-lapses model: (term in breadth_who_lapses.csv, name)
EXPERIENCE = [("tenure_1y", "Tenure"), ("n_tried", "Tried")]
# The views: (item in sentiment.csv, name)
VIEWS = [
    ("Chatbot use is currently positive for them", "PositiveNow"),
    ("Expects chatbots to be positive over next 3 years", "PositiveFuture"),
]


def group_rows(row, name, description, kind="share"):
    """Lapsed and current users' share (%) or mean as two macros.

    Args:
        row: A results row with lapsed_pct and current_pct (shares) or lapsed_mean and
            current_mean (means).
        name: The start of the macro names.
        description: What the measure is.
        kind: "share" or "mean".

    Returns:
        Two (macro name, value, description) rows: {name}Lapsed{Share|Mean}, {name}Current{Share|Mean}.
    """
    column, digits, suffix = (
        ("pct", 0, "Share") if kind == "share" else ("mean", 1, "Mean")
    )
    return [
        (
            f"{name}Lapsed{suffix}",
            latex.text_number(row[f"lapsed_{column}"], digits),
            f"{description}: lapsed users ({'%' if kind == 'share' else 'mean'})",
        ),
        (
            f"{name}Current{suffix}",
            latex.text_number(row[f"current_{column}"], digits),
            "current users",
        ),
    ]


def estimate_rows(row, prefix, name, suffix, description):
    """A model's lapsed estimate, its 95% interval and its BH q-value as three macros.

    Args:
        row: A results row with {prefix}_estimate, {prefix}_ci_lo, {prefix}_ci_hi and {prefix}_q.
        prefix: The model's column prefix (m1, m2, adj).
        name: The start of the macro names.
        suffix: OR (an adjusted odds ratio) or Diff (an adjusted difference).
        description: What the estimate is.

    Returns:
        Three (macro name, value, description) rows: {name}{suffix}, {name}{suffix}CI, {name}{suffix}Q.
    """
    return [
        *io.interval_rows(
            f"{name}{suffix}",
            "",
            row[f"{prefix}_estimate"],
            row[f"{prefix}_ci_lo"],
            row[f"{prefix}_ci_hi"],
            description,
        ),
        (f"{name}{suffix}Q", latex.text_p(row[f"{prefix}_q"], "q"), "BH q-value"),
    ]


# ---------------------------------------------------------------- samples and overview
def samples():
    """The overview's shares and the model samples."""
    sentiment = io.load(SECTION, "sentiment")
    sizes = io.load(SECTION, "group_sizes")
    consistent = io.load(SECTION, "consistent_vs_all")
    ame = io.load(SECTION, "predictors_of_lapsing_ame")
    who = io.numbers(SECTION, "who_lapses")
    effects = io.numbers(SECTION, "benefits_harms")
    items = io.load(SECTION, "benefits_harms_items")
    breadth = io.numbers(SECTION, "breadth")
    con = io.numbers(SECTION, "consistent_lapsed")
    groups = io.numbers(SECTION, "group_comparisons")
    positive, negative = (
        io.row(items, item="Any benefit"),
        io.row(items, item="Received incorrect information"),
    )
    return "Overview and samples", [
        (
            "LapsedTenureSixMonthsShare",
            latex.text_number(groups["lapsed_tenure_six_months_pct"], 0),
            "lapsed users who had used chatbots for 6 months or more (%)",
        ),
        (
            "LapsedModelN",
            latex.text_count(io.cell(sentiment, "m1_n", item=VIEWS[0][0])),
            "respondents in the models with the demographic controls (complete cases)",
        ),
        (
            "LapsedModelLapsedN",
            latex.text_count(who["demographic_model_lapsed_n"]),
            "of whom lapsed users",
        ),
        (
            "LapsedModelCurrentN",
            latex.text_count(who["demographic_model_current_n"]),
            "of whom current users",
        ),
        (
            "LapsedPredictorsN",
            latex.text_count(ame["n"].iloc[0]),
            "respondents in the predictors-of-lapsing model",
        ),
        (
            "LapsedPredictorsLapsedN",
            latex.text_count(who["predictors_model_lapsed_n"]),
            "of whom lapsed users",
        ),
        (
            "LapsedPredictorsCurrentN",
            latex.text_count(who["predictors_model_current_n"]),
            "of whom current users",
        ),
        (
            "LapsedPositiveEffectsN",
            latex.text_count(effects["positive_effects_respondents_n"]),
            "respondents with a valid positive-effects answer, lapsed core sample",
        ),
        (
            "LapsedPositiveEffectsCurrentN",
            latex.text_count(positive["current_n"]),
            "of whom current users",
        ),
        (
            "LapsedPositiveEffectsLapsedN",
            latex.text_count(positive["lapsed_n"]),
            "of whom lapsed users",
        ),
        (
            "LapsedNegativeEffectsN",
            latex.text_count(effects["negative_effects_respondents_n"]),
            "respondents with a valid negative-effects answer, lapsed core sample",
        ),
        (
            "LapsedNegativeEffectsCurrentN",
            latex.text_count(negative["current_n"]),
            "of whom current users",
        ),
        (
            "LapsedNegativeEffectsLapsedN",
            latex.text_count(negative["lapsed_n"]),
            "of whom lapsed users",
        ),
        (
            "LapsedConsistentN",
            latex.text_count(
                io.cell(
                    consistent, "value_consistent", analysis="sample", stat="n lapsed"
                )
            ),
            "consistent lapsed users, lapsed core sample",
        ),
        (
            "LapsedConsistentRegressionN",
            latex.text_count(con["consistent_regression_n"]),
            "consistent lapsed users, lapsed regression sample",
        ),
        (
            "LapsedInconsistentN",
            latex.text_count(con["inconsistent_regression_n"]),
            "lapsed users whose present-tense answers contradict lapsed use, lapsed regression sample",
        ),
        (
            "LapsedLightN",
            latex.text_count(io.cell(sizes, "n", group="light")),
            "light current users, lapsed core sample",
        ),
        (
            "LapsedLightRegressionN",
            latex.text_count(breadth["light_regression_n"]),
            "light current users, lapsed regression sample",
        ),
    ]


# ---------------------------------------------------------------- demographics
def demographics():
    """Who lapses: unadjusted shares and the joint tests of the demographic model."""
    raw = io.load(SECTION, "who_lapses_raw")
    joint = io.load(SECTION, "who_lapses_joint")
    who = io.numbers(SECTION, "who_lapses")
    rows = []
    for item, name in RAW_DEMOGRAPHICS:
        row = io.row(raw, item=item)
        rows += [
            *group_rows(row, f"Lapsed{name}", item),
            (
                f"Lapsed{name}Q",
                latex.text_p(row["q"], "q"),
                "Fisher's exact, BH q-value",
            ),
        ]
    for variable, name in JOINT_TESTS:
        row = io.row(joint, variable=variable)
        rows += [
            (
                f"LapsedJoint{name}",
                latex.text_chi2(row["statistic"], row["df"]),
                f"{row['label']}: joint Wald test, who-lapses model",
            ),
            (f"LapsedJoint{name}Q", latex.text_p(row["q"], "q"), "BH q-value"),
        ]
    rows.append(
        (
            "LapsedJointOtherMinQ",
            latex.text_number(who["other_joint_min_q"], 3),
            "lowest q of the joint tests of gender, race, Hispanic origin and household language",
        )
    )
    return "Demographics (who_lapses_raw, who_lapses_joint)", rows


# ---------------------------------------------------------------- benefits and negative effects
def benefits_harms():
    """Benefits and negative effects: counts, any benefit, the items and the benefit gap."""
    counts = io.load(SECTION, "benefits_harms_counts")
    items = io.load(SECTION, "benefits_harms_items")
    effects = io.numbers(SECTION, "benefits_harms")
    rows = []
    for item, name in [
        ("Number of benefits (0-8)", "Benefits"),
        ("Number of harms (0-11)", "Negative"),
    ]:
        row = io.row(counts, item=item)
        rows += [
            *group_rows(row, f"Lapsed{name}", item, "mean"),
            (
                f"Lapsed{name}RawQ",
                latex.text_p(row["raw_q"], "q"),
                "Mann-Whitney, BH q-value",
            ),
            *estimate_rows(
                row, "m1", f"Lapsed{name}", "Diff", "adjusted difference, demographics"
            ),
        ]
    benefits = io.row(counts, item="Number of benefits (0-8)")
    rows += [
        *estimate_rows(
            benefits,
            "m2",
            "LapsedBenefitsNarrowness",
            "Diff",
            "adjusted difference in the number of benefits, demographics and narrowness",
        ),
        (
            "LapsedBenefitsGapExplained",
            latex.text_number(benefits["pct_gap_explained"], 0),
            "share of the benefits gap accounted for by narrowness (%)",
        ),
    ]
    any_benefit = io.row(items, item="Any benefit")
    rows += [
        (
            "LapsedAnyBenefitCurrentShare",
            latex.text_number(any_benefit["current_pct"], 0),
            "current users reporting at least one positive effect (%)",
        ),
        (
            "LapsedNoBenefitLapsedShare",
            latex.text_number(effects["no_benefit_lapsed_pct"], 0),
            "lapsed users reporting no positive effect (%)",
        ),
        (
            "LapsedAnyBenefitRawQ",
            latex.text_p(any_benefit["raw_q"], "q"),
            "Fisher's exact, BH q-value",
        ),
        *estimate_rows(
            any_benefit,
            "m1",
            "LapsedAnyBenefit",
            "OR",
            "any benefit, aOR, demographics",
        ),
        *estimate_rows(
            any_benefit,
            "m2",
            "LapsedAnyBenefitNarrowness",
            "OR",
            "any benefit, aOR, demographics and narrowness",
        ),
        (
            "LapsedBenefitItemsMaxRawQ",
            latex.text_number(effects["benefit_items_max_raw_q"], 3),
            "highest raw q over the 8 positive effects",
        ),
        (
            "LapsedBenefitItemsMaxQ",
            latex.text_p(effects["benefit_items_max_m1_q"], "q"),
            "highest adjusted q over the 8 positive effects",
        ),
    ]
    for item, name in HARMS:
        row = io.row(items, item=item)
        rows += [
            *group_rows(row, f"Lapsed{name}", item),
            (
                f"Lapsed{name}RawQ",
                latex.text_p(row["raw_q"], "q"),
                "Fisher's exact, BH q-value",
            ),
            *estimate_rows(
                row, "m1", f"Lapsed{name}", "OR", f"{item}, aOR, demographics"
            ),
        ]
    rows.append(
        (
            "LapsedHarmsDifferN",
            latex.text_count(effects["harms_differ_n"]),
            "negative effects that differ before and after adjustment (q below 0.05)",
        )
    )
    return (
        "Benefits and negative effects (benefits_harms_counts, benefits_harms_items)",
        rows,
    )


# ---------------------------------------------------------------- narrower use
def breadth():
    """Narrower use: the breadth measures and the experience terms of the who-lapses model."""
    table = io.load(SECTION, "breadth")
    experience = io.load(SECTION, "breadth_who_lapses")
    numbers = io.numbers(SECTION, "breadth")
    rows = [
        (
            "LapsedBreadthMaxRawQ",
            latex.text_p(numbers["breadth_max_raw_q"], "q"),
            "highest raw q over the breadth measures",
        ),
        (
            "LapsedBreadthMaxQ",
            latex.text_p(numbers["breadth_max_adj_q"], "q"),
            "highest adjusted q over the breadth measures",
        ),
    ]
    for item, name, kind in BREADTH:
        row = io.row(table, item=item)
        rows += [
            *group_rows(row, f"Lapsed{name}", item, kind),
            *estimate_rows(
                row,
                "adj",
                f"Lapsed{name}",
                "OR" if kind == "share" else "Diff",
                f"{item}, adjusted, demographics",
            ),
        ]
    for term, name in EXPERIENCE:
        row = io.row(experience, term=term)
        rows += [
            (
                f"LapsedExperience{name}OR",
                latex.text_number(row["estimate"]),
                f"{row['label']}: aOR of lapsing, demographics and experience",
            ),
            (
                f"LapsedExperience{name}ORCI",
                latex.text_interval(row["ci_lo"], row["ci_hi"]),
                "95% CI",
            ),
            (f"LapsedExperience{name}ORQ", latex.text_p(row["q"], "q"), "BH q-value"),
        ]
    return "Narrower use (breadth, breadth_who_lapses)", rows


# ---------------------------------------------------------------- views on AI
def views():
    """Views on AI: shares, and the lapsed aOR with demographics and with narrowness and benefits."""
    sentiment = io.load(SECTION, "sentiment")
    groups = io.numbers(SECTION, "group_comparisons")
    rows = []
    for item, name in VIEWS:
        row = io.row(sentiment, item=item)
        rows += [
            *group_rows(row, f"Lapsed{name}", item),
            (
                f"Lapsed{name}RawQ",
                latex.text_p(row["raw_q"], "q"),
                "Fisher's exact, BH q-value",
            ),
            *estimate_rows(
                row, "m1", f"Lapsed{name}", "OR", f"{item}, aOR, demographics"
            ),
            *estimate_rows(
                row,
                "m2",
                f"Lapsed{name}Full",
                "OR",
                f"{item}, aOR, demographics, narrowness and number of benefits",
            ),
        ]
    rows += [
        (
            "LapsedMeasuresN",
            latex.text_count(groups["measures_n"]),
            "measures of views and narrowness compared",
        ),
        (
            "LapsedMeasuresVsCurrentN",
            latex.text_count(groups["measures_vs_current_significant_n"]),
            "of which lapsed and current users differ (q below 0.05)",
        ),
        (
            "LapsedMeasuresVsLightN",
            latex.text_count(groups["measures_vs_light_significant_n"]),
            "of which lapsed and light current users differ (q below 0.05)",
        ),
    ]
    return "Views on AI (sentiment, group_measures)", rows


# ---------------------------------------------------------------- consistent lapsed users
def consistent():
    """The robustness check with consistent lapsed users."""
    numbers = io.numbers(SECTION, "consistent_lapsed")
    return "Consistent lapsed users (consistent_vs_all)", [
        (
            "LapsedConsistentComparisonsN",
            latex.text_count(numbers["main_comparisons_n"]),
            "main comparisons of lapsed and current users",
        ),
        (
            "LapsedConsistentSameDirectionN",
            latex.text_count(numbers["same_direction_n"]),
            "of which the estimate keeps its direction with consistent lapsed users",
        ),
        (
            "LapsedConsistentLargerN",
            latex.text_count(numbers["larger_n"]),
            "of which the estimate is farther from the null",
        ),
    ]


BLOCKS = [samples, demographics, benefits_harms, breadth, views, consistent]


def main():
    """Write outputs/latex_macros/lapsed_users/numbers.tex."""
    io.build_macros(BLOCKS, SECTION)


if __name__ == "__main__":
    main()
