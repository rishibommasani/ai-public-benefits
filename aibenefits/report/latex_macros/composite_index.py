"""Macros for the numbers the text quotes on the benefits index: who benefits, substitution,
usage intensity, the index weights and GDP-B.

Reads outputs/results/composite_index/:
    run_cbi.py            main_specification_{coefficients,fit}, main_specification_wald_tests,
                          summary_statistics, what_ai_replaces, professional_or_paid,
                          usefulness_new_vs_substituted,
                          usefulness_within_respondent, benefits_gap_by_alternative,
                          new_activity_fit, substitution_regressions_coefficients,
                          power_users_gini, intensive_extensive_margins_{coefficients,tests},
                          and numbers_cbi
    run_index_weights.py  index_weights_leave_one_item_out, effects_reweighted and
                          numbers_index_weights
    run_gdpb_validation.py  gdpb_weights, gdpb_weights_fit, gdpb_regression_fit and
                          numbers_gdpb_validation (skipped when the comparison was not run:
                          it needs the private GDP-B export)
"""

from aibenefits.analysis.composite_index.data import SUBSTITUTE_LABELS
from aibenefits.analysis.utils.recode import DOMAIN_KEYS, DOMAIN_LABELS
from aibenefits.report.utils import io, latex
from aibenefits.sample.codebook import DOMAINS

SECTION = "composite_index"
# Each domain's codebook stem, by domain key: macro names use it (FINANCES -> Finances)
DOMAIN_STEMS = {key: DOMAINS[number - 1] for number, key in DOMAIN_KEYS.items()}
# Coefficients of the main specification (column 3) quoted with their intervals: (name, term)
QUOTED_COEFFICIENTS = [
    ("Asian", "race=Asian"),
    ("Black", "race=Black"),
    ("Male", "gender=Male"),
    ("OtherParty", "party=Something else"),
    ("Republican", "party=Republican"),
    ("Gemini", "chatbot=Gemini"),
    ("FewTimesWeek", "frequency=A few times a week"),
    ("OnceDay", "frequency=About once a day"),
    ("MultipleDay", "frequency=Multiple times a day"),
] + [(latex.camel(stem), f"use_{key}") for key, stem in DOMAIN_STEMS.items()]
# Weekly-time groups as parts of macro names (time_0 ... time_5)
TIME_GROUP_NAMES = [
    "UnderFifteen",
    "FifteenThirty",
    "ThirtySixty",
    "OneThree",
    "ThreeFive",
    "FivePlus",
]
# Index-gap breadth groups as parts of macro names, and their numbers_cbi names
BREADTH_GROUPS = [
    ("One", "one"),
    ("Two", "two"),
    ("Three", "three"),
    ("Four", "four"),
    ("FivePlus", "five_plus"),
    ("FourOrMore", "four_or_more"),
]


def coefficient_rows(table, model, term, name, description):
    """A coefficient and its 95% interval as two macros.

    Args:
        table: A coefficients CSV (model, term, estimate, ci_lo, ci_hi).
        model: The model (column).
        term: The term.
        name: The macro name, without the Coef or CI suffix.
        description: What the coefficient is.

    Returns:
        Two (macro name, value, description) rows.
    """
    row = io.row(table, model=model, term=term)
    return io.interval_rows(
        name, "Coef", row["estimate"], row["ci_lo"], row["ci_hi"], f"{description} (SD)"
    )


def wald_rows(tests, family, what):
    """A family of Wald tests as macros: each test and its BH q-value.

    Args:
        tests: main_specification_wald_tests.
        family: The family (User features or Usage features).
        what: The family, as described in the comments.

    Returns:
        Two (macro name, value, description) rows per test, in the CSV's order.
    """
    rows = []
    for _, test in tests[tests["family"] == family].iterrows():
        rows.append(
            (
                f"BenefitsWald{test['test']}",
                latex.text_chi2(test["statistic"], test["df"]),
                f"{what}: {test['test']}, Wald test on main specification table col. 3",
            )
        )
        rows.append(
            (
                f"BenefitsQ{test['test']}",
                latex.text_p(test["q"], "q"),
                f"{test['test']}: BH q-value",
            )
        )
    return rows


# ---------------------------------------------------------------- who benefits
def benefits_methods():
    """Samples, the index's scale and the correlations of its parts."""
    fit = io.load(SECTION, "main_specification_fit")
    summary = io.load(SECTION, "summary_statistics")
    numbers = io.numbers(SECTION, "cbi")
    rows = [
        (
            "BenefitsRespondents",
            latex.text_count(io.cell(fit, "n", model=3)),
            "regression sample",
        ),
        (
            "BenefitsDescriptiveRespondents",
            latex.text_count(numbers["descriptive_n"]),
            "core sample, index defined (descriptive statistics)",
        ),
        (
            "BenefitsIndexMean",
            latex.text_number(io.cell(summary, "mean", variable="cbi")),
            "mean index, core sample, index defined (winsorized, summary statistics table)",
        ),
        (
            "BenefitsIndexSD",
            latex.text_number(io.cell(summary, "sd", variable="cbi")),
            "its SD",
        ),
        (
            "BenefitsStandardizedMean",
            latex.text_number(numbers["index_mean"]),
            "mean index, regression sample (not winsorized): the constant the models standardize with",
        ),
        ("BenefitsStandardizedSD", latex.text_number(numbers["index_sd"]), "its SD"),
        (
            "BenefitsPositiveEffectSD",
            latex.text_number(numbers["positive_effect_sd"]),
            "one more positive effect (1/16 index point), in SD",
        ),
        (
            "BenefitsBothEffectsShare",
            latex.text_number(numbers["both_effects_pct"], 1),
            "at least one positive and one negative effect (%), core sample",
        ),
    ]
    for name, key, label in [
        ("PositiveUsefulness", "positive_usefulness", "rho(P, U)"),
        ("PositiveNegative", "positive_negative", "rho(P, N)"),
        ("UsefulnessNegative", "usefulness_negative", "rho(U, N)"),
    ]:
        rows += [
            (
                f"BenefitsCorr{name}",
                latex.text_number(numbers[f"corr_{key}"]),
                f"Pearson {label}",
            ),
            (
                f"BenefitsCorr{name}P",
                latex.text_p(numbers[f"corr_{key}_p"]),
                "its p-value",
            ),
        ]
    return "Methods", rows


def benefits_distribution():
    """The distribution of net benefits (core sample, index defined)."""
    numbers = io.numbers(SECTION, "cbi")
    return "Distribution of net benefits (core sample, index defined)", [
        (
            "BenefitsPositiveIndexShare",
            latex.text_number(numbers["positive_index_pct"], 1),
            "index above zero (%)",
        ),
        (
            "BenefitsPositiveIndexShareRounded",
            latex.text_number(numbers["positive_index_pct"], 0),
            "the same, rounded",
        ),
        (
            "BenefitsPositiveIndexN",
            latex.text_count(numbers["positive_index_n"]),
            "index above zero (respondents)",
        ),
        (
            "BenefitsPositiveIndexNegativeDoubleShare",
            latex.text_number(numbers["positive_index_negative_double_pct"], 1),
            "index above zero if negative effects count double (%)",
        ),
        (
            "BenefitsPositiveIndexNegativeDoubleShareRounded",
            latex.text_number(numbers["positive_index_negative_double_pct"], 0),
            "the same, rounded",
        ),
        (
            "BenefitsPositiveIndexNegativeTripleShare",
            latex.text_number(numbers["positive_index_negative_triple_pct"], 1),
            "index above zero if negative effects count triple (%)",
        ),
        (
            "BenefitsPositiveIndexNegativeTripleShareRounded",
            latex.text_number(numbers["positive_index_negative_triple_pct"], 0),
            "the same, rounded",
        ),
        (
            "BenefitsPositiveIndexRatedPositiveShare",
            latex.text_number(numbers["positive_index_rated_positive_pct"], 1),
            "rate their chatbot use as positive, index above zero (%)",
        ),
        (
            "BenefitsPositiveIndexRatedPositiveShareRounded",
            latex.text_number(numbers["positive_index_rated_positive_pct"], 0),
            "the same, rounded",
        ),
        (
            "BenefitsOtherIndexRatedPositiveShare",
            latex.text_number(numbers["other_index_rated_positive_pct"], 1),
            "rate their chatbot use as positive, index zero or below (%)",
        ),
        (
            "BenefitsOtherIndexRatedPositiveShareRounded",
            latex.text_number(numbers["other_index_rated_positive_pct"], 0),
            "the same, rounded",
        ),
        (
            "BenefitsMeanBenefit",
            latex.text_number(numbers["mean_benefit"]),
            "mean of (P + U) / 2",
        ),
        (
            "BenefitsMeanNegative",
            latex.text_number(numbers["mean_negative"]),
            "mean of N",
        ),
        ("BenefitsMeanIndex", latex.text_number(numbers["mean_index"]), "mean index"),
        (
            "BenefitsGiniBenefit",
            latex.text_number(numbers["gini_benefit"]),
            "Gini of (P + U) / 2",
        ),
        (
            "BenefitsGiniIndex",
            latex.text_number(numbers["gini_index"]),
            "Gini of the index",
        ),
        (
            "BenefitsTopFifthShare",
            latex.text_number(numbers["top_fifth_index_share_pct"], 0),
            "share of the summed index held by the top 20% (%)",
        ),
        (
            "BenefitsBottomHalfShare",
            latex.text_number(numbers["bottom_half_index_share_pct"], 0),
            "share of the summed index held by the bottom 50% (%)",
        ),
    ]


def benefits_user_features():
    """User features: Wald tests, rescaled coefficients and covariate counts."""
    tests = io.load(SECTION, "main_specification_wald_tests")
    numbers = io.numbers(SECTION, "cbi")
    return "User features (main specification table, column 3 unless stated)", [
        *wald_rows(tests, "User features", "user features"),
        (
            "BenefitsAsianIndexPoints",
            latex.text_number(numbers["asian_index_points"]),
            "Asian coefficient in index points",
        ),
        (
            "BenefitsAsianPositiveEffects",
            latex.text_number(numbers["asian_positive_effects"], 1),
            "Asian coefficient in positive effects (1/16 index point each)",
        ),
        (
            "BenefitsOtherPartyN",
            latex.text_count(numbers["other_party_n"]),
            "respondents with another party",
        ),
        (
            "BenefitsGenderOtherN",
            latex.text_count(numbers["gender_other_n"]),
            "respondents with gender other or prefer not to say",
        ),
        (
            "BenefitsIncomePreferNotN",
            latex.text_count(numbers["income_prefer_not_n"]),
            "respondents preferring not to give their income",
        ),
        (
            "BenefitsRaceOtherN",
            latex.text_count(numbers["race_other_n"]),
            "respondents coded multiracial or other",
        ),
        (
            "BenefitsLessThanHighSchoolN",
            latex.text_count(numbers["less_than_high_school_n"]),
            "respondents without a high school degree (coded below bachelor's)",
        ),
        (
            "BenefitsBlackNarrowing",
            latex.text_number(numbers["black_narrowing_pct"], 0),
            "Black coefficient, col. 1 to col. 3 (% smaller)",
        ),
        (
            "BenefitsRepublicanNarrowing",
            latex.text_number(numbers["republican_narrowing_pct"], 0),
            "Republican coefficient, col. 1 to col. 3 (% smaller)",
        ),
    ]


def benefits_usage_features():
    """Usage features: R^2, nested F-tests, Shapley shares, Wald tests and rescaled coefficients."""
    fit = io.load(SECTION, "main_specification_fit")
    tests = io.load(SECTION, "main_specification_wald_tests")
    coefficients = io.load(SECTION, "main_specification_coefficients")
    numbers = io.numbers(SECTION, "cbi")
    rows = [
        (
            f"BenefitsRsquared{word}",
            latex.text_number(100 * io.cell(fit, "r2", model=model), 1),
            f"R^2, col. {model} (%)",
        )
        for model, word in [(1, "One"), (2, "Two"), (3, "Three")]
    ]
    for name, label in [
        ("UsageCharacteristics", "col. 2 vs 1"),
        ("Categories", "col. 3 vs 2"),
    ]:
        test = {
            column: io.cell(tests, column, family="Nested F-tests", test=name)
            for column in ("statistic", "df", "df_residual", "q")
        }
        rows += [
            (
                f"BenefitsNestedF{name}",
                latex.text_f(test["statistic"], test["df"], test["df_residual"]),
                f"nested F-test, {label} (classical, not robust)",
            ),
            (
                f"BenefitsNestedF{name}Q",
                latex.text_p(test["q"], "q"),
                "BH q-value, over the two F-tests",
            ),
        ]
    rows += [
        (
            "BenefitsShapleyUsage",
            latex.text_number(numbers["shapley_usage_pct"], 0),
            "Shapley share of R^2, col. 3: usage (%)",
        ),
        (
            "BenefitsShapleyUsageCharacteristics",
            latex.text_number(numbers["shapley_usage_characteristics_pct"], 0),
            "of which usage characteristics (%)",
        ),
        (
            "BenefitsShapleyCategories",
            latex.text_number(numbers["shapley_categories_pct"], 0),
            "of which household activity categories (%)",
        ),
        (
            "BenefitsShapleyDemographics",
            latex.text_number(numbers["shapley_demographics_pct"], 0),
            "demographics (%)",
        ),
        (
            "BenefitsShapleyChatbot",
            latex.text_number(numbers["shapley_chatbot_pct"], 0),
            "chatbot fixed effects (%)",
        ),
        *wald_rows(tests, "Usage features", "usage features"),
        (
            "BenefitsMultipleDayPositiveEffects",
            latex.text_number(numbers["multiple_day_positive_effects"], 1),
            "multiple times a day, in positive effects (1/16 index point each)",
        ),
        (
            "BenefitsMultipleDayColumnTwo",
            latex.text_number(
                io.cell(
                    coefficients,
                    "estimate",
                    model=2,
                    term="frequency=Multiple times a day",
                )
            ),
            "multiple times a day, col. 2 (SD)",
        ),
        (
            "BenefitsMultipleDayReduction",
            latex.text_number(numbers["multiple_day_reduction_pct"], 0),
            "multiple times a day, col. 2 to col. 3 (% smaller)",
        ),
        (
            "BenefitsWeeklyOrLessN",
            latex.text_count(numbers["weekly_or_less_n"]),
            "respondents using chatbots once a week or less",
        ),
        (
            "BenefitsWeeklyOrLessShare",
            latex.text_number(numbers["weekly_or_less_pct"], 1),
            "their share of the regression sample (%)",
        ),
    ]
    return "Usage features", rows


def benefits_coefficients():
    """The coefficients quoted with their intervals (main specification, column 3)."""
    coefficients = io.load(SECTION, "main_specification_coefficients")
    rows = []
    for name, term in QUOTED_COEFFICIENTS:
        rows += coefficient_rows(
            coefficients,
            3,
            term,
            f"Benefits{name}",
            f"{term}, main specification table col. 3",
        )
    return "Coefficients and 95% confidence intervals", rows


# ---------------------------------------------------------------- substitution
def substitution_what_ai_replaces():
    """What AI replaces, over respondent-category pairs and by category."""
    by_domain = io.load(SECTION, "what_ai_replaces")
    market = io.load(SECTION, "professional_or_paid")
    market_summary = io.row(market, group="summary")
    numbers = io.numbers(SECTION, "cbi")
    alternatives = [name for name in SUBSTITUTE_LABELS if name != "new_activity"]
    return (
        "What AI replaces (fig10_what_ai_replaces; shares of respondent-category pairs)",
        [
            (
                "SubstitutionRespondents",
                latex.text_count(market_summary["n"]),
                "core sample, at least one category with a valid substitution answer",
            ),
            (
                "SubstitutionPairs",
                latex.text_count(io.cell(by_domain, "n", domain="All domains")),
                "respondent-category pairs with a valid substitution answer",
            ),
            (
                "SubstitutionPairsInUse",
                latex.text_count(numbers["pairs_in_use_n"]),
                "respondent-category pairs in use, valid or invalid substitution answer",
            ),
            (
                "SubstitutionNewShare",
                latex.text_number(
                    io.cell(by_domain, "new_activity", domain="All domains"), 1
                ),
                "pairs with a new activity (%)",
            ),
            *[
                (
                    f"SubstitutionShare{latex.camel(name)}",
                    latex.text_number(
                        io.cell(by_domain, name, domain="All domains"), 0
                    ),
                    f"pairs where AI replaced: {SUBSTITUTE_LABELS[name]} (%)",
                )
                for name in alternatives
            ],
            *[
                (
                    f"SubstitutionProfessional{latex.camel(DOMAIN_STEMS[key])}",
                    latex.text_number(
                        io.cell(by_domain, "professional", domain=label), 0
                    ),
                    f"AI replaced a professional: {label} (% of the category's users)",
                )
                for key, label in DOMAIN_LABELS.items()
            ],
            (
                "SubstitutionMoreUsefulMin",
                latex.text_number(numbers["more_useful_min_pct"], 0),
                "AI more useful than what it replaced: lowest category (%)",
            ),
            (
                "SubstitutionMoreUsefulMax",
                latex.text_number(numbers["more_useful_max_pct"], 0),
                "highest category (%)",
            ),
            (
                "SubstitutionProfessionalOrPaidShare",
                latex.text_number(market_summary["share_pct"], 1),
                "AI replaced a professional or a paid product in at least one category (%, core sample)",
            ),
            *[
                (
                    f"SubstitutionProfessionalOrPaid{latex.camel(DOMAIN_STEMS[key])}",
                    latex.text_number(io.cell(market, "share_pct", domain=label), 1),
                    f"AI replaced a professional or a paid product: {label} (%, core sample)",
                )
                for key, label in DOMAIN_LABELS.items()
            ],
            (
                "SubstitutionPaidAloneMoreUseful",
                latex.text_number(numbers["paid_alone_more_useful_pct"], 1),
                "AI more useful, pairs where AI replaced only a professional or a paid product (%, core sample)",
            ),
        ],
    )


def substitution_new_vs_substituted():
    """Usefulness of AI in new and in substituted activities."""
    usefulness = io.load(SECTION, "usefulness_new_vs_substituted")
    within = io.load(SECTION, "usefulness_within_respondent")
    return "New versus substituted activities (fig11_new_vs_substituted)", [
        (
            "SubstitutionUsefulnessNew",
            latex.text_number(io.cell(usefulness, "new", domain="All domains")),
            "mean usefulness (0-4), new activities",
        ),
        (
            "SubstitutionUsefulnessSubstituted",
            latex.text_number(io.cell(usefulness, "substituted", domain="All domains")),
            "mean usefulness (0-4), substituted activities",
        ),
        (
            "SubstitutionBothKindsN",
            latex.text_count(io.cell(within, "n_respondents", comparison="Same")),
            "respondents with both new and substituted categories",
        ),
        (
            "SubstitutionWithinGap",
            latex.text_number(io.cell(within, "mean_gap", comparison="Same")),
            "their mean gap, new minus substituted",
        ),
        (
            "SubstitutionWithinLower",
            latex.text_number(io.cell(within, "share", comparison="Lower in new"), 0),
            "lower in new (%)",
        ),
        (
            "SubstitutionWithinSame",
            latex.text_number(io.cell(within, "share", comparison="Same"), 0),
            "the same (%)",
        ),
        (
            "SubstitutionWithinHigher",
            latex.text_number(io.cell(within, "share", comparison="Higher in new"), 0),
            "higher in new (%)",
        ),
    ]


def substitution_benefits():
    """Benefits and what AI replaces: index gaps by alternative and by breadth."""
    gaps = io.load(SECTION, "benefits_gap_by_alternative")
    numbers = io.numbers(SECTION, "cbi")
    return (
        "Benefits and what AI replaces (fig12_benefits_by_replacement; gaps in SD, same number of categories)",
        [
            (
                "SubstitutionReplacementN",
                latex.text_count(numbers["replacement_n"]),
                "respondents: core sample, index defined, a valid substitution answer",
            ),
            *[
                (
                    f"SubstitutionGap{latex.camel(name)}",
                    latex.text_number(io.cell(gaps, "same_breadth", row=label)),
                    f"AI replaced it in at least one category vs never: {label}",
                )
                for name, label in SUBSTITUTE_LABELS.items()
            ],
            *[
                (
                    f"SubstitutionMarketGap{word}",
                    latex.text_number(numbers[f"market_gap_{key}_sd"]),
                    f"replaced a market input vs not, {key.replace('_', ' ')} categories (SD)",
                )
                for word, key in BREADTH_GROUPS
            ],
            (
                "SubstitutionSavedTimeShare",
                latex.text_number(numbers["saved_time_pct"], 0),
                "report that it saved them time (%), core sample",
            ),
        ],
    )


def substitution_regressions():
    """The new-activity and substitution regressions tables (regression sample)."""
    with_new = io.load(SECTION, "new_activity_fit")
    coefficients = io.load(SECTION, "substitution_regressions_coefficients")
    numbers = io.numbers(SECTION, "cbi")
    return (
        "New activities and substitution regressions (tab_new_activity, tab_substitution_regressions; SD)",
        [
            (
                "SubstitutionNewActivityN",
                latex.text_count(io.cell(with_new, "n_new_activity", model=3)),
                "respondents with at least one new activity, regression sample",
            ),
            (
                "SubstitutionNewActivityCoefMin",
                latex.text_number(numbers["new_activity_coef_min"]),
                "has a new activity: smallest coefficient across the columns",
            ),
            (
                "SubstitutionNewActivityCoefMax",
                latex.text_number(numbers["new_activity_coef_max"]),
                "largest",
            ),
            (
                "SubstitutionNewActivityPMin",
                latex.text_p(numbers["new_activity_p_min"]),
                "has a new activity: smallest p-value across the columns",
            ),
            *coefficient_rows(
                coefficients,
                1,
                "share_market",
                "SubstitutionMarketInput",
                "market input share, substitution regressions table col. 1",
            ),
            (
                "SubstitutionMarketInputDrop",
                latex.text_number(numbers["market_input_drop_pct"], 0),
                "market input share, col. 1 to col. 2 (% smaller)",
            ),
            (
                "SubstitutionProfessionalCoefMin",
                latex.text_number(numbers["professional_share_coef_min"]),
                "professional share, cols. 3-4: smaller coefficient",
            ),
            (
                "SubstitutionProfessionalCoefMax",
                latex.text_number(numbers["professional_share_coef_max"]),
                "larger",
            ),
        ],
    )


# ---------------------------------------------------------------- usage intensity
def intensity_power_users():
    """Power users (fig13_power_users_gini; core sample, index defined)."""
    power = io.load(SECTION, "power_users_gini")
    numbers = io.numbers(SECTION, "cbi")
    share = "power users' share (%)"
    return "Power users (fig13_power_users_gini; core sample, index defined)", [
        (
            "IntensityPowerUsersN",
            latex.text_count(io.cell(power, "n, power users", measure="Respondents")),
            "power users",
        ),
        (
            "IntensityOtherUsersN",
            latex.text_count(io.cell(power, "n, other users", measure="Respondents")),
            "other users",
        ),
        (
            "IntensityPowerUsersShare",
            latex.text_number(io.cell(power, share, measure="Respondents"), 1),
            "power users' share of respondents (%)",
        ),
        (
            "IntensityPowerUsersIndexShare",
            latex.text_number(io.cell(power, share, measure="CBI"), 1),
            "their share of the summed index (%)",
        ),
        (
            "IntensityPowerUsersNegativeShare",
            latex.text_number(io.cell(power, share, measure="Harms"), 1),
            "their share of total negative effects N (%)",
        ),
        (
            "IntensityPowerUsersPerPerson",
            latex.text_number(
                io.cell(power, "per person, power users / others", measure="CBI")
            ),
            "mean index, power users / other users",
        ),
        (
            "IntensityPowerUsersFiveHours",
            latex.text_number(numbers["power_users_five_hours_pct"], 0),
            "power users spending 5+ hours a week (%)",
        ),
        (
            "IntensityOtherUsersFiveHours",
            latex.text_number(numbers["other_users_five_hours_pct"], 0),
            "other users spending 5+ hours a week (%)",
        ),
        (
            "IntensityGiniIndexPower",
            latex.text_number(io.cell(power, "Gini, power users", measure="CBI")),
            "Gini of the index, power users",
        ),
        (
            "IntensityGiniIndexOther",
            latex.text_number(io.cell(power, "Gini, other users", measure="CBI")),
            "Gini of the index, other users",
        ),
        (
            "IntensityGiniNegativePower",
            latex.text_number(io.cell(power, "Gini, power users", measure="Harms")),
            "Gini of N, power users",
        ),
        (
            "IntensityGiniNegativeOther",
            latex.text_number(io.cell(power, "Gini, other users", measure="Harms")),
            "Gini of N, other users",
        ),
    ]


def intensity_margins():
    """The intensive and extensive margins table: group sizes, Wald tests and coefficients."""
    coefficients = io.load(SECTION, "intensive_extensive_margins_coefficients")
    tests = io.load(SECTION, "intensive_extensive_margins_tests", dtype={"model": str})
    numbers = io.numbers(SECTION, "cbi")
    rows = [
        (
            f"IntensityTime{name}N",
            latex.text_count(numbers[f"time_group_{group}_n"]),
            f"respondents: time group {group}",
        )
        for group, name in enumerate(TIME_GROUP_NAMES)
    ]
    for name, test, model, description in [
        (
            "Time",
            "weekly_time",
            "1",
            "weekly time, jointly, intensive/extensive margins table col. 1",
        ),
        ("Categories", "categories", "2", "categories, jointly, col. 2"),
        (
            "EqualCategories",
            "equal_categories",
            "2",
            "equal category coefficients, col. 2",
        ),
        (
            "Interactions",
            "time_x_categories",
            "3",
            "weekly-time score x categories, jointly, col. 3",
        ),
        (
            "FullInteractions",
            "full_interactions",
            "full",
            "all 50 weekly-time group x category interactions, jointly",
        ),
    ]:
        row = {
            column: io.cell(tests, column, test=test, model=model)
            for column in ("statistic", "df", "p", "q")
        }
        rows += [
            (
                f"IntensityWald{name}",
                latex.text_chi2(row["statistic"], row["df"]),
                description,
            ),
            (f"IntensityWald{name}P", latex.text_p(row["p"]), "its p-value"),
            (
                f"IntensityWald{name}Q",
                latex.text_p(row["q"], "q"),
                "its BH q-value (family: the usage-intensity tests)",
            ),
        ]
    for group, name in enumerate(TIME_GROUP_NAMES[1:], start=1):
        rows += coefficient_rows(
            coefficients,
            1,
            f"time_{group}",
            f"IntensityTime{name}",
            f"time group {group} vs under 15 minutes, intensive/extensive margins table col. 1",
        )
    rows += [
        (
            "IntensityFirstStep",
            latex.text_number(
                io.cell(coefficients, "estimate", model=1, term="time_1")
            ),
            "under 15 to 15-30 minutes (SD)",
        ),
        (
            "IntensityLastStep",
            latex.text_number(numbers["last_step_sd"]),
            "1-3 hours to 5 hours or more (SD)",
        ),
        (
            "IntensityFirstStepPositiveEffects",
            latex.text_number(numbers["first_step_positive_effects"], 1),
            "under 15 to 15-30 minutes, in positive effects (1/16 index point each)",
        ),
        (
            "IntensityLastStepPositiveEffects",
            latex.text_number(numbers["last_step_positive_effects"], 1),
            "1-3 hours to 5 hours or more, in positive effects (1/16 index point each)",
        ),
        *coefficient_rows(
            coefficients,
            2,
            "average_category",
            "IntensityAverageCategory",
            "average category coefficient, col. 2",
        ),
        (
            "IntensityCategoryPositiveEffects",
            latex.text_number(numbers["category_positive_effects"]),
            "average category coefficient, col. 2, in positive effects",
        ),
        (
            "IntensityShrinkMin",
            latex.text_number(numbers["shrink_min_pct"], 0),
            "time coefficients, col. 1 to col. 2: smallest drop (%)",
        ),
        (
            "IntensityShrinkMax",
            latex.text_number(numbers["shrink_max_pct"], 0),
            "largest drop (%)",
        ),
        (
            "IntensityTimeFivePlusColumnTwo",
            latex.text_number(
                io.cell(coefficients, "estimate", model=2, term="time_5")
            ),
            "5 hours or more, col. 2 (SD)",
        ),
    ]
    for key, label in DOMAIN_LABELS.items():
        rows += coefficient_rows(
            coefficients,
            2,
            f"use_{key}",
            f"Intensity{latex.camel(DOMAIN_STEMS[key])}",
            f"{label}, intensive/extensive margins table col. 2",
        )
    return "Intensive and extensive margins table", rows


# ---------------------------------------------------------------- index weights
def index_weights():
    """Leave one item out, the weights triangle and the reweighted effects."""
    items = io.load(SECTION, "index_weights_leave_one_item_out")
    reweighted = io.load(SECTION, "effects_reweighted")
    numbers = io.numbers(SECTION, "index_weights")
    return "Index weights (run_index_weights.py)", [
        (
            "IndexLeaveOneOutMin",
            latex.text_number(numbers["leave_one_out_min"], 3),
            "lowest Spearman correlation, index vs index without one of its items",
        ),
        (
            "IndexLeaveOneOutMax",
            latex.text_number(numbers["leave_one_out_max"], 3),
            "highest",
        ),
        (
            "IndexLeaveOneOutIncorrectInfo",
            latex.text_number(
                io.cell(items, "spearman", item="Received incorrect information"), 3
            ),
            "without incorrect information",
        ),
        (
            "IndexLeaveOneOutMoreTime",
            latex.text_number(
                io.cell(items, "spearman", item="Spent more time than intended"), 3
            ),
            "without more time than intended",
        ),
        (
            "IndexHoldsMin",
            latex.text_number(numbers["holds_min_pct"], 0),
            "weightings where a regressor significant at the baseline holds: lowest panel (%)",
        ),
        (
            "IndexHoldsMax",
            latex.text_number(numbers["holds_max_pct"], 0),
            "highest panel (%)",
        ),
        (
            "IndexReweightedSavedTimeAdults",
            latex.text_number(
                io.cell(reweighted, "us_adults_millions", item="benefit_saved_time"), 0
            ),
            "US adults saving time, frequency- and age-matched (millions)",
        ),
    ]


# ---------------------------------------------------------------- GDP-B
def gdpb():
    """The comparison with GDP-B (only after run_gdpb_validation.py, which needs the private GDP-B export)."""
    if not all(
        io.exists(SECTION, name)
        for name in (
            "numbers_gdpb_validation",
            "gdpb_weights",
            "gdpb_weights_fit",
            "gdpb_regression_fit",
        )
    ):
        return None
    numbers = io.numbers(SECTION, "gdpb_validation")
    weights, fit = (
        io.load(SECTION, "gdpb_weights"),
        io.load(SECTION, "gdpb_weights_fit"),
    )
    regression = io.load(SECTION, "gdpb_regression_fit")

    def correlation(level, measure, method):
        """A correlation with GDP-B, in percent, as a macro value."""
        return latex.text_number(
            100 * io.cell(fit, method, level=level, measure=measure), 0
        )

    rows = [
        (
            "GdpbRegressionN",
            latex.text_count(numbers["regression_n"]),
            "respondents in our regression sample",
        ),
        (
            "GdpbExportN",
            latex.text_count(numbers["gdpb_export_n"]),
            "core-sample respondents in GDP-B's cleaned November 2026 samples",
        ),
        (
            "GdpbExportNewN",
            latex.text_count(numbers["gdpb_export_new_n"]),
            "of which new GDP-B respondents",
        ),
        (
            "GdpbExportRecontactN",
            latex.text_count(numbers["gdpb_export_recontact_n"]),
            "of which recontacted GDP-B respondents",
        ),
        (
            "GdpbInBothN",
            latex.text_count(numbers["in_both_n"]),
            "regression-sample respondents also in the GDP-B wave",
        ),
        (
            "GdpbMatchedN",
            latex.text_count(numbers["matched_n"]),
            "matched sample: in the regression sample, every covariate",
        ),
        (
            "GdpbMatchedShare",
            latex.text_number(numbers["matched_share_pct"], 0),
            "matched sample, share of the regression sample (%)",
        ),
        (
            "GdpbMatchedNewN",
            latex.text_count(numbers["matched_new_n"]),
            "matched sample: new GDP-B respondents",
        ),
        (
            "GdpbMatchedRecontactN",
            latex.text_count(numbers["matched_recontact_n"]),
            "matched sample: recontacted GDP-B respondents",
        ),
        (
            "GdpbKeepAccessLowestPrice",
            latex.text_number(numbers["keep_access_lowest_price_pct"], 0),
            "keeping access at the lowest offer (%)",
        ),
        (
            "GdpbKeepAccessHighestPrice",
            latex.text_number(numbers["keep_access_highest_price_pct"], 0),
            "keeping access at the highest offer (%)",
        ),
        (
            "GdpbAmeLnPrice",
            latex.text_number(numbers["ame_ln_price_accept"], 3),
            "average marginal effect of ln(price) on accepting the offer",
        ),
        (
            "GdpbCovariatesN",
            latex.text_count(numbers["covariates_n"]),
            "GDP-B Table 4 (col. 3) covariates used",
        ),
        (
            "GdpbKeepAccess",
            latex.text_number(numbers["keep_access_pct"], 0),
            "matched sample keeping access (%)",
        ),
        (
            "GdpbAgedFiftyFivePlusMatched",
            latex.text_number(numbers["aged_55_plus_matched_pct"], 0),
            "aged 55+, matched (%)",
        ),
        (
            "GdpbAgedFiftyFivePlusAll",
            latex.text_number(numbers["aged_55_plus_all_pct"], 0),
            "aged 55+, regression sample (%)",
        ),
        (
            "GdpbMaleMatched",
            latex.text_number(numbers["male_matched_pct"], 0),
            "male, matched (%)",
        ),
        (
            "GdpbMaleAll",
            latex.text_number(numbers["male_all_pct"], 0),
            "male, regression sample (%)",
        ),
        (
            "GdpbMeanIndexAll",
            latex.text_number(numbers["mean_index_all"]),
            "mean benefits index, regression sample",
        ),
        (
            "GdpbMeanIndexMatched",
            latex.text_number(numbers["mean_index_matched"]),
            "mean benefits index, matched sample",
        ),
        (
            "GdpbLnPriceCoef",
            latex.text_number(numbers["ln_price_coef"], 3),
            "GDP-B logit coefficient on ln(price)",
        ),
    ]
    for name, element in [("Positive", "b1"), ("Usefulness", "b2"), ("Negative", "h")]:
        rows.append(
            (
                f"GdpbThreeWeight{name}",
                latex.text_number(
                    io.cell(
                        weights, "Constrained LS", level="3 components", element=element
                    ),
                    3,
                ),
                f"constrained LS weight on {element}, 3 components",
            )
        )
    rows.append(
        (
            "GdpbThreeUnconstrainedNegative",
            latex.text_number(
                io.cell(weights, "Unconstrained LS", level="3 components", element="h")
            ),
            "unconstrained LS weight on negative effects, 3 components",
        )
    )
    for word, measure in [("In", "in sample"), ("Out", "out of sample")]:
        for name, method in [
            ("Index", "CBI"),
            ("Constrained", "Constrained LS"),
            ("Unconstrained", "Unconstrained LS"),
        ]:
            rows.append(
                (
                    f"GdpbThreeCorr{word}{name}",
                    correlation("3 components", measure, method),
                    f"corr. with GDP-B {measure}, {method}, 3 components (%)",
                )
            )
        for name, method in [
            ("Constrained", "Constrained LS"),
            ("Unconstrained", "Unconstrained LS"),
        ]:
            rows.append(
                (
                    f"GdpbItemsCorr{word}{name}",
                    correlation("29 items", measure, method),
                    f"corr. with GDP-B {measure}, {method}, 29 items (%)",
                )
            )
    rows += [
        (
            "GdpbItemsKept",
            latex.text_count(numbers["items_kept_n"]),
            "items with a non-zero constrained LS weight (of 29)",
        ),
        (
            "GdpbItemsZero",
            latex.text_count(numbers["items_zero_n"]),
            "items the constrained LS sets to zero (of 29)",
        ),
        (
            "GdpbItemsKeptCategories",
            latex.text_count(numbers["items_kept_categories_n"]),
            "of which categories",
        ),
        (
            "GdpbItemsKeptPositive",
            latex.text_count(numbers["items_kept_positive_n"]),
            "of which positive effects",
        ),
        (
            "GdpbItemsKeptNegative",
            latex.text_count(numbers["items_kept_negative_n"]),
            "of which negative effects",
        ),
        (
            "GdpbFinancesWeight",
            latex.text_number(
                io.cell(
                    weights, "Constrained LS", level="29 items", element="b2_finances"
                )
            ),
            "constrained LS weight, usefulness in personal finances",
        ),
        (
            "GdpbFinancesRatio",
            latex.text_number(numbers["finances_ratio"], 1),
            "relative to the index weight of 0.5",
        ),
        (
            "GdpbOtherRaceN",
            latex.text_count(numbers["other_race_n"]),
            "matched respondents of other race",
        ),
        (
            "GdpbFoldsNotConverged",
            latex.text_count(numbers["folds_not_converged_n"]),
            "cross-validation training sets whose GDP-B logit did not converge",
        ),
        (
            "GdpbNoOtherRaceFoldsNotConverged",
            latex.text_count(numbers["no_other_race_folds_not_converged_n"]),
            "the same, without the other-race indicator",
        ),
        (
            "GdpbNoOtherRaceCorrOutIndex",
            latex.text_number(100 * numbers["no_other_race_corr_out_index"], 0),
            "out of sample, benefits index, without the other-race indicator (%)",
        ),
        (
            "GdpbNoOtherRaceCorrOutThree",
            latex.text_number(100 * numbers["no_other_race_corr_out_three"], 0),
            "out of sample, constrained LS, 3 components (%)",
        ),
        (
            "GdpbNoOtherRaceCorrOutItems",
            latex.text_number(100 * numbers["no_other_race_corr_out_items"], 0),
            "out of sample, constrained LS, 29 items (%)",
        ),
        (
            "GdpbCorrWithIndexThree",
            latex.text_number(numbers["corr_with_index_3"]),
            "correlation of the constrained LS index (3 components) with the benefits index",
        ),
        (
            "GdpbCorrWithIndexItems",
            latex.text_number(numbers["corr_with_index_29"]),
            "correlation of the constrained LS index (29 items) with the benefits index",
        ),
        (
            "GdpbFreqDailyIndex",
            latex.text_number(numbers["daily_abs_coef_index"]),
            "multiple times a day, benefits index",
        ),
        (
            "GdpbFreqDailyThree",
            latex.text_number(numbers["daily_abs_coef_three"]),
            "multiple times a day, 3 components",
        ),
        (
            "GdpbFreqDailyItems",
            latex.text_number(numbers["daily_abs_coef_items"]),
            "multiple times a day, 29 items",
        ),
        (
            "GdpbAsianThree",
            latex.text_number(numbers["asian_abs_coef_three"]),
            "Asian, 3 components",
        ),
        (
            "GdpbPaidThree",
            latex.text_number(numbers["paid_abs_coef_three"]),
            "paid access, 3 components",
        ),
        (
            "GdpbGraduateItems",
            latex.text_number(numbers["graduate_abs_coef_items"]),
            "graduate degree gap, 29 items",
        ),
        (
            "GdpbUsageShareIndex",
            latex.text_number(numbers["shapley_usage_index_pct"], 0),
            "share of R^2 from usage, benefits index (%)",
        ),
        (
            "GdpbUsageShareThree",
            latex.text_number(numbers["shapley_usage_three_pct"], 0),
            "share of R^2 from usage, 3 components (%)",
        ),
        (
            "GdpbCategoriesShareItems",
            latex.text_number(numbers["shapley_categories_items_pct"], 0),
            "share of R^2 from categories, 29 items (%)",
        ),
        (
            "GdpbRsqItems",
            latex.text_number(io.cell(regression, "r2", model="29 items")),
            "R^2, 29 items",
        ),
    ]
    for name, key in [
        ("Female", "female"),
        ("Asian", "asian"),
        ("WorkUse", "work_use"),
        ("Paid", "paid"),
    ]:
        rows.append(
            (
                f"GdpbAme{name}",
                latex.text_number(numbers[f"ame_{key}"], 3),
                f"average marginal effect on keeping access: {key}",
            )
        )
    return "GDP-B (run_gdpb_validation.py)", rows


BLOCKS = [
    benefits_methods,
    benefits_distribution,
    benefits_user_features,
    benefits_usage_features,
    benefits_coefficients,
    substitution_what_ai_replaces,
    substitution_new_vs_substituted,
    substitution_benefits,
    substitution_regressions,
    intensity_power_users,
    intensity_margins,
    index_weights,
    gdpb,
]


def main():
    """Write outputs/latex_macros/composite_index/numbers.tex."""
    io.build_macros(BLOCKS, SECTION)


if __name__ == "__main__":
    main()
