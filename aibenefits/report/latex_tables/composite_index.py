"""The composite index LaTeX tables.

Every number comes from outputs/results/composite_index/, written by run_cbi.py,
run_index_weights.py and run_gdpb_validation.py:

    tab_summary_statistics                  summary_statistics (run_cbi)
        Percentiles, mean, SD and N of the index and its three parts, winsorized at P01/P99
    tab_main_specification                  main_specification_{coefficients,fit} (run_cbi)
        The index on user and usage features, three nested models, with the Shapley-Owen split of R^2
    tab_what_ai_replaces                    what_ai_replaces (run_cbi)
        What AI replaced in each category, new activities, and AI more useful (core sample)
    tab_new_activity                        new_activity_{coefficients,fit} (run_cbi)
        The index on having at least one new activity, three nested models
    tab_substitution_regressions            substitution_regressions_{coefficients,fit} (run_cbi)
        The index on the shares of categories in which AI replaced each alternative, four models
    tab_intensive_extensive_margins         intensive_extensive_margins_{coefficients,fit,tests} (run_cbi)
        Weekly time (intensive) vs categories (extensive), with Wald tests
    tab_time_x_categories                   intensive_extensive_margins_{coefficients,fit,tests} (run_cbi)
        The weekly time x category interactions of the margins table, column (3), and their joint test
    tab_effects_reweighted                  effects_reweighted (run_index_weights)
        Shares of each effect, unweighted and reweighted to US chatbot users, and the weighting margins
        (their target shares rounded to sum to 100)
    tab_index_weights_main_specification    index_weights_main_specification_{coefficients,fit} (run_index_weights)
        The main specification under five indexes
    tab_index_correlations                  index_weights_correlations (run_index_weights)
        The correlations between the five indexes
    tab_gdpb_weights                        gdpb_weights, gdpb_weights_fit (run_gdpb_validation)
        Index weights that best match the GDP-B valuation, and their fit
    tab_gdpb_regression                     gdpb_regression_{coefficients,fit} (run_gdpb_validation)
        The main specification with the GDP-B-matched weights

Tables go to outputs/latex_tables/composite_index/. A GDP-B table whose CSVs are missing is
skipped (the GDP-B comparison needs the proprietary GDP-B export, so its CSVs exist only where it
was run). Regression cells are the coefficient with stars (*** p < 0.01, ** p < 0.05,
* p < 0.10; nominal, not corrected for multiple testing) over its HC3 standard error in
parentheses. Labels are in the figures' words (report/utils/labels.py).

Run, from the repo root, after those scripts:
    uv run python -m aibenefits.report.latex_tables.composite_index [STEM ...]
"""

import pandas as pd

from aibenefits.analysis.composite_index.data import (
    B2_PARTS,
    DOMAIN_BLOCK,
    INDEX_NAMES,
    SHAPLEY_GROUPS,
    SUBSTITUTE_LABELS,
    WEEKLY_TIME_LABELS,
)
from aibenefits.analysis.utils.recode import (
    BENEFIT_INDICATORS,
    DOMAIN_INDICATORS,
    DOMAIN_LABELS,
    HARM_INDICATORS,
    wording,
)
from aibenefits.report.utils import io, labels, latex

SECTION = "composite_index"
ALL_DOMAINS = labels.category("All domains")


# ---------------------------------------------------------------- rows and labels
# In the figures' words
SHAPLEY_HEADER = r"Shapley decomposition of $R^2$ (share of $R^2$ in brackets)"
# The Shapley-Owen blocks (SHAPLEY_GROUPS keys) as the tables name them
SHAPLEY_LABELS = {
    "Demographics": "Demographics",
    "Chatbot fixed effects": labels.COVARIATES["chatbot"],
    "Usage characteristics": "Usage characteristics",
    DOMAIN_BLOCK: DOMAIN_BLOCK,
}
# The rows of a main-specification table: (covariate, its terms shown, in order). A term
# "variable=level" is a level of a categorical covariate, under a header naming its reference
# level; a bare term is a 0/1 or count regressor, one row. Other gender, income not reported,
# other party and other chatbot are in every model but not shown.
TABLE_ROWS = [
    ("age", ["age=35-44", "age=45-54", "age=55+"]),
    ("gender", ["gender=Male"]),
    ("income", ["income=50-99k", "income=100k+"]),
    ("education", ["education=Bachelor's", "education=Graduate"]),
    ("race", ["race=Black", "race=Asian", "race=Other"]),
    ("hispanic", ["hispanic"]),
    ("party", ["party=Independent", "party=Republican"]),
    ("other_language", ["other_language"]),
    (
        "chatbot",
        ["chatbot=Claude", "chatbot=Gemini"],
    ),
    (
        "frequency",
        [
            "frequency=A few times a week",
            "frequency=About once a day",
            "frequency=Multiple times a day",
        ],
    ),
    ("n_chatbots", ["n_chatbots"]),
    ("work_use", ["work_use"]),
    ("paid", ["paid"]),
    (DOMAIN_BLOCK, DOMAIN_INDICATORS),
]


# ---------------------------------------------------------------- reading the results
def read(name):
    """A results CSV of the section, read at full precision, with the model column as text.

    Args:
        name: The CSV's name under outputs/results/composite_index/, without ".csv".

    Returns:
        The table.
    """
    return io.load(SECTION, name, float_precision="round_trip", dtype={"model": str})


def read_regressions(name):
    """The models of a regression table, and their Shapley-Owen split of R^2, in column order.

    Reads <name>_coefficients.csv (model, term, estimate, se, p) and <name>_fit.csv (one row per
    model, in the order of the table's columns: n, r2, and the share of R^2 of each
    SHAPLEY_GROUPS block the model has).

    Args:
        name: The tables' common name, without "_coefficients" or "_fit".

    Returns:
        (models, shapley): {model: {"estimate", "se", "p": {term: value}, "n", "r2"}} and
        {model: {block: share of R^2}}, the blocks missing or NaN for a model left out.
    """
    coefficients, fit = read(f"{name}_coefficients"), read(f"{name}_fit")
    models, shapley = {}, {}
    for model, row in fit.set_index("model").iterrows():
        terms = coefficients[coefficients["model"] == model].set_index("term")
        models[model] = {
            "estimate": terms["estimate"].to_dict(),
            "se": terms["se"].to_dict(),
            "p": terms["p"].to_dict(),
            "n": int(row["n"]),
            "r2": row["r2"],
        }
        shapley[model] = {
            group: row[group]
            for group in SHAPLEY_GROUPS
            if group in row.index and pd.notna(row[group])
        }
    return models, shapley


# ---------------------------------------------------------------- labels
def effect_label(column):
    """Table label of an effect column (benefit_* or harm_*): its figure name.

    Args:
        column: The effect's indicator column.

    Returns:
        The label, as LaTeX.
    """
    return latex.label(labels.effect(wording(column)))


def category_label(key):
    """Table label of a household activity category: its figure name.

    Args:
        key: The category's key (utils.recode.DOMAIN_KEYS value).

    Returns:
        The label, as LaTeX.
    """
    return latex.label(labels.category(DOMAIN_LABELS[key]))


def coefficient_blocks(models):
    """The coefficient blocks of a main-specification table, one per TABLE_ROWS covariate.

    Args:
        models: The models, in column order, as read_regressions gives them.

    Returns:
        A list of blocks (lists of LaTeX lines).
    """
    n_columns = len(models) + 1
    blocks = []
    for covariate, terms in TABLE_ROWS:
        if covariate == DOMAIN_BLOCK:
            block = [latex.section_header(latex.label(DOMAIN_BLOCK), n_columns)]
            for term in terms:
                block += latex.coefficient_rows(
                    models, term, category_label(term.removeprefix("use_"))
                )
        elif "=" in terms[0]:
            name = latex.reference(
                labels.COVARIATES[covariate], labels.reference_level(covariate)
            )
            block = [latex.section_header(latex.label(name), n_columns)]
            for term in terms:
                block += latex.coefficient_rows(
                    models,
                    term,
                    latex.label(labels.level(covariate, term.split("=", 1)[1])),
                )
        else:
            block = latex.coefficient_rows(
                models,
                terms[0],
                latex.label(labels.COVARIATES[covariate]),
                indent=False,
            )
        blocks.append(block)
    return blocks


def regression_table(models, shapley, header_lines):
    """A main-specification table: one column per model, with the rows of TABLE_ROWS.

    Below the coefficient blocks come observations, R^2, and the Shapley-Owen split of each
    model's R^2 (each share with its percent of R^2; blank where a model lacks a block).

    Args:
        models: {model: model}, in column order, as read_regressions gives them.
        shapley: {model: {block: share of R^2}}, as read_regressions gives it.
        header_lines: The LaTeX header rows, above the rule before the first block.

    Returns:
        The table's LaTeX lines.
    """
    models_list = list(models.values())
    shapley_block = [latex.section_header(SHAPLEY_HEADER, len(models) + 1)]
    for group in SHAPLEY_GROUPS:
        cells = []
        for name, model in models.items():
            share = shapley[name].get(group)
            cells.append(
                ""
                if share is None
                else f"{share:.3f} [{100 * share / model['r2']:.0f}\\%]"
            )
        shapley_block.append(
            latex.row(rf"\quad {latex.label(SHAPLEY_LABELS[group])}", cells)
        )
    return latex.tabular(
        len(models),
        header_lines,
        [
            coefficient_blocks(models_list),
            [[latex.observations_row(models_list), latex.r_squared_row(models_list)]],
            [shapley_block],
        ],
    )


SUMMARY_ROWS = {
    "cbi": r"Benefits index ($B_i$)",
    "b1": "Positive effects (0--8)",
    "b2": "Usefulness (0--4)",
    "h": "Negative effects (0--11)",
}
SUMMARY_STATISTICS = ["p01", "p25", "p50", "p75", "p99", "mean", "sd"]


def table_summary_statistics():
    """The summary statistics table of the index and its three parts.

    Reads summary_statistics.csv (by variable: p01, p25, p50, p75, p99, mean, sd and n) and
    writes one row per SUMMARY_ROWS variable.

    Returns:
        The table's LaTeX lines.
    """
    table = read("summary_statistics").set_index("variable")
    header = [latex.row("", ["P01", "P25", "P50", "P75", "P99", "Mean", "SD", "n"])]
    rows = [
        latex.row(
            label,
            [latex.decimal(table.loc[variable, s]) for s in SUMMARY_STATISTICS]
            + [latex.count(table.loc[variable, "n"])],
        )
        for variable, label in SUMMARY_ROWS.items()
    ]
    return latex.tabular(len(SUMMARY_STATISTICS) + 1, header, [[rows]])


def table_main_specification():
    """The main specification table: the index on user and usage features, three nested models.

    Reads main_specification_coefficients.csv and main_specification_fit.csv.

    Returns:
        The table's LaTeX lines.
    """
    models, shapley = read_regressions("main_specification")
    return regression_table(models, shapley, [latex.numbered_header(len(models))])


# Wald tests of the intensive and extensive margins table: (test, label)
MARGIN_TESTS = [
    ("weekly_time", "Weekly time, jointly"),
    ("categories", "Household activity categories, jointly"),
    ("equal_categories", "Equal category coefficients"),
    ("time_x_categories", r"Weekly time $\times$ categories, jointly"),
]


def table_intensive_extensive_margins():
    """The intensive (weekly time) vs extensive (categories) margins table, with Wald tests.

    Reads intensive_extensive_margins_{coefficients,fit}.csv for the three models' weekly time,
    category and average category coefficients, and intensive_extensive_margins_tests.csv (test,
    model, statistic, df, p, q) for the MARGIN_TESTS rows, each with its BH q-value.

    Returns:
        The table's LaTeX lines.
    """
    models, _ = read_regressions("intensive_extensive_margins")
    tests = read("intensive_extensive_margins_tests").set_index(["test", "model"])
    models_list = list(models.values())
    n_columns = len(models) + 1
    header = [
        latex.numbered_header(len(models)),
        latex.row(
            "", ["Intensive", "+ Household activity categories", "+ Interactions"]
        ),
    ]
    intensive = [
        latex.section_header(
            latex.reference("Intensive margin: weekly time", WEEKLY_TIME_LABELS[0]),
            n_columns,
        )
    ]
    for group in range(1, 6):
        intensive += latex.coefficient_rows(
            models_list, f"time_{group}", WEEKLY_TIME_LABELS[group]
        )
    extensive = [
        latex.section_header(
            "Extensive margin: household activity categories", n_columns
        )
    ]
    for name in DOMAIN_INDICATORS:
        extensive += latex.coefficient_rows(
            models_list, name, category_label(name.removeprefix("use_"))
        )
    # The average category coefficient: the return to one more category
    extensive += latex.coefficient_rows(
        models_list, "average_category", "Average category coefficient"
    )

    wald = [latex.section_header("Wald tests", n_columns)]
    for test, label in MARGIN_TESTS:
        cells = []
        for model in models:
            if (test, model) in tests.index:
                row = tests.loc[(test, model)]
                cells.append((row["statistic"], int(row["df"]), row["p"], row["q"]))
            else:
                cells.append(None)
        wald += latex.wald_row(label, cells)

    controls = [
        latex.row("Demographics", ["Yes"] * len(models)),
        latex.row(latex.label(labels.COVARIATES["chatbot"]), ["Yes"] * len(models)),
        latex.row(r"Weekly time $\times$ categories", ["No", "No", "Yes"]),
        latex.observations_row(models_list),
        latex.r_squared_row(models_list),
    ]
    return latex.tabular(
        len(models), header, [[intensive, extensive, wald], [controls]]
    )


def table_index_correlations():
    """The correlations between the five indexes, lower triangle.

    Reads index_weights_correlations.csv (index, then one column per index, in INDEX_NAMES order).

    Returns:
        The table's LaTeX lines.
    """
    corr = read("index_weights_correlations").set_index("index")
    names = list(corr.index)
    header = [latex.numbered_header(len(names))]
    rows = [
        latex.row(
            f"({i + 1}) {latex.label(INDEX_NAMES[name])}",
            [
                f"{corr.loc[name, other]:.2f}" if j <= i else ""
                for j, other in enumerate(names)
            ],
        )
        for i, name in enumerate(names)
    ]
    return latex.tabular(len(names), header, [[rows]])


def table_time_x_categories():
    """The weekly time x category interactions of the margins table's last column, and their joint test.

    Reads intensive_extensive_margins_{coefficients,fit}.csv (the last model's time_x_<category>
    terms) and intensive_extensive_margins_tests.csv (the time_x_categories test, with its BH
    q-value).

    Returns:
        The table's LaTeX lines.
    """
    models, _ = read_regressions("intensive_extensive_margins")
    model = list(models)[-1]
    interactions = []
    for name in DOMAIN_INDICATORS:
        key = name.removeprefix("use_")
        interactions += latex.coefficient_rows(
            [models[model]], f"time_x_{key}", category_label(key), indent=False
        )
    test = (
        read("intensive_extensive_margins_tests")
        .set_index(["test", "model"])
        .loc[("time_x_categories", model)]
    )
    footer = [
        latex.row(
            "Joint Wald test",
            [
                rf"$\chi^2({int(test['df'])}) = {test['statistic']:.1f}$, "
                f"{latex.p_text(test['p'])}, {latex.p_text(test['q'], 'q')}"
            ],
        ),
        latex.observations_row([models[model]]),
    ]
    return latex.tabular(
        1,
        [latex.row("", [r"Weekly time $\times$ category"])],
        [[interactions], [footer]],
    )


# The substitutes that AI replaced, as against a new activity (the what-AI-replaces table's spanned columns)
REPLACED = [name for name in SUBSTITUTE_LABELS if name != "new_activity"]


def alternative_label(name):
    """Table label of an alternative: its figure name.

    Args:
        name: The alternative's key (SUBSTITUTE_LABELS).

    Returns:
        The label, as LaTeX.
    """
    return latex.label(labels.alternative(SUBSTITUTE_LABELS[name]))


def table_what_ai_replaces():
    """What AI replaces in each household activity category, and whether AI is more useful.

    Reads what_ai_replaces.csv (core sample): one row per category and the pooled "All domains"
    row, with n (users with a valid substitution answer), the share (%) for whom AI replaced
    each alternative or is a new activity, and the share saying AI is more useful than what it
    replaced (among those who compared).

    Returns:
        The table's LaTeX lines.
    """
    table = read("what_ai_replaces")

    def cells(row):
        """The cells of one row: n, the shares replaced, new activity and more useful."""
        return (
            [latex.count(row["n"])]
            + [f"{row[name]:.1f}" for name in REPLACED]
            + [f"{row['new_activity']:.1f}", f"{row['more_useful']:.1f}"]
        )

    header = [
        *latex.spanned_header(
            [r"AI replaced (\% of category users)"], len(REPLACED), first=3
        ),
        latex.row(
            "Category",
            [
                "$N$",
                *[alternative_label(name) for name in REPLACED],
                r"New activity (\%)",
                r"More useful (\%)",
            ],
        ),
    ]
    categories = [
        latex.row(latex.label(labels.category(row["domain"])), cells(row))
        for _, row in table.iloc[:-1].iterrows()
    ]
    pooled = [latex.row(latex.label(ALL_DOMAINS), cells(table.iloc[-1]))]
    return latex.tabular(len(REPLACED) + 3, header, [[categories], [pooled]])


def controls_rows(models, usage, categories):
    """The controls rows of the new-activity and substitution regressions tables.

    Args:
        models: The models, in column order.
        usage: Whether each column controls for usage characteristics.
        categories: Whether each column has the household activity category indicators.

    Returns:
        The LaTeX lines: demographics, chatbot fixed effects, usage, categories (Yes/No).
    """

    def yes_no(flags):
        """Yes/No cells."""
        return ["Yes" if flag else "No" for flag in flags]

    return [
        latex.row("Demographics", ["Yes"] * len(models)),
        latex.row(latex.label(labels.COVARIATES["chatbot"]), ["Yes"] * len(models)),
        latex.row(latex.label(SHAPLEY_LABELS["Usage characteristics"]), yes_no(usage)),
        latex.row(latex.label(DOMAIN_BLOCK), yes_no(categories)),
    ]


def table_new_activity():
    """The index on having at least one new activity, with the main specification's controls.

    Reads new_activity_coefficients.csv and new_activity_fit.csv (with n_new_activity, the
    respondents with a new activity in each model).

    Returns:
        The table's LaTeX lines.
    """
    models, _ = read_regressions("new_activity")
    with_new = read("new_activity_fit").set_index("model")["n_new_activity"]
    models_list = list(models.values())
    coefficients = latex.coefficient_rows(
        models_list, "has_new_activity", "Has at least one new activity", indent=False
    )
    rows = [
        *controls_rows(models_list, [False, True, True], [False, False, True]),
        latex.row(
            "Respondents with a new activity",
            [latex.count(with_new[name]) for name in models],
        ),
        latex.observations_row(models_list),
        latex.r_squared_row(models_list),
    ]
    return latex.tabular(
        len(models), [latex.numbered_header(len(models))], [[coefficients], [rows]]
    )


def table_substitution_regressions():
    """The index on the share of categories in which AI replaced each alternative.

    Reads substitution_regressions_coefficients.csv and substitution_regressions_fit.csv: a
    market input (a professional or a paid product) in columns 1 and 2, each alternative in
    columns 3 and 4, and the number of categories (dropped in column 4, which has the category
    indicators).

    Returns:
        The table's LaTeX lines.
    """
    models, _ = read_regressions("substitution_regressions")
    models_list = list(models.values())
    n_columns = len(models) + 1
    shares = [
        latex.section_header("Share of categories in which AI replaced", n_columns),
        *latex.coefficient_rows(
            models_list, "share_market", "A market input (professional or paid)"
        ),
    ]
    for name in SUBSTITUTE_LABELS:
        shares += latex.coefficient_rows(
            models_list, f"share_{name}", alternative_label(name)
        )
    breadth = [
        latex.section_header("Breadth", n_columns),
        *latex.coefficient_rows(
            models_list, "n_domains", "Number of household activity categories"
        ),
    ]
    rows = [
        *controls_rows(
            models_list, [False, True, True, True], [False, False, False, True]
        ),
        latex.observations_row(models_list),
        latex.r_squared_row(models_list),
    ]
    return latex.tabular(
        len(models), [latex.numbered_header(len(models))], [[shares, breadth], [rows]]
    )


# Rows of the effects-reweighted table that are not single effects, and the label of each margin's first level
EFFECT_SUMMARY_LABELS = {
    "any_positive": "At least one positive effect",
    "any_negative": "At least one negative effect",
    "no_negative": "No negative effects",
}
MARGIN_FIRST_LABELS = {
    "frequency": "Uses chatbots several times a day or more",
    "age": "Age 18--24",
}


def rounded_to_100(shares):
    """Whole-number shares that sum to 100, by largest-remainder rounding.

    Args:
        shares: Shares (%) that sum to 100.

    Returns:
        A list of ints, in the order of shares: each share rounded down, then one added to the
        shares with the largest remainders until they sum to 100.
    """
    shares = pd.Series(list(shares), dtype=float)
    floors = shares.floordiv(1).astype(int)
    extra = int(round(100 - floors.sum()))
    floors[(shares - floors).sort_values(ascending=False).index[:extra]] += 1
    return floors.tolist()


def table_effects_reweighted():
    """The shares of each effect, unweighted and reweighted to US chatbot users.

    Reads effects_reweighted.csv (group, item, unweighted, reweighted, us_adults_millions): the
    positive and negative effects, then the weighting margins (frequency and age). A margin's
    reweighted column, its target shares, is rounded to sum to 100.

    Returns:
        The table's LaTeX lines.
    """
    table = read("effects_reweighted")

    def rows(group):
        """The table rows of one group of effects_reweighted.csv.

        An effect is labeled with its figure name (or EFFECT_SUMMARY_LABELS); a weighting
        margin's first level is labeled from MARGIN_FIRST_LABELS, its other levels by their item.
        A margin's reweighted shares are rounded to sum to 100.

        Args:
            group: The group: "positive", "negative", "frequency" or "age".

        Returns:
            The LaTeX lines, one per item.
        """
        group_rows = table[table["group"] == group]
        reweighted = (
            rounded_to_100(group_rows["reweighted"])
            if group in MARGIN_FIRST_LABELS
            else [f"{value:.0f}" for value in group_rows["reweighted"]]
        )
        lines = []
        for k, row in enumerate(group_rows.itertuples(index=False)):
            if group in MARGIN_FIRST_LABELS:
                label = MARGIN_FIRST_LABELS[group] if k == 0 else row.item
            elif row.item in EFFECT_SUMMARY_LABELS:
                label = EFFECT_SUMMARY_LABELS[row.item]
            else:
                label = effect_label(row.item)
            lines.append(
                latex.row(
                    rf"\quad {label}",
                    [
                        f"{row.unweighted:.0f}",
                        f"{reweighted[k]}",
                        f"{row.us_adults_millions:.0f}",
                    ],
                )
            )
        return lines

    header = [
        latex.row(
            "", [r"\multicolumn{2}{c}{Share of users (\%)}", "Estimated US adults"]
        ),
        r"\cmidrule(lr){2-3}",
        latex.row("", ["Unweighted", "Reweighted", "(millions)"]),
    ]
    positive = [latex.section_header("Positive effects", 4), *rows("positive")]
    negative = [latex.section_header("Negative effects", 4), *rows("negative")]
    margins = [
        latex.section_header(r"Weighting margins: our sample vs.\ US chatbot users", 4),
        *rows("frequency"),
        *rows("age"),
    ]
    return latex.tabular(3, header, [[positive, negative], [margins]])


def table_index_weights_main_specification():
    """The main specification under five indexes, one column per index.

    Reads index_weights_main_specification_coefficients.csv and
    index_weights_main_specification_fit.csv.

    Returns:
        The table's LaTeX lines.
    """
    models, shapley = read_regressions("index_weights_main_specification")
    header = [
        latex.numbered_header(len(models)),
        latex.row("", [latex.label(INDEX_NAMES[name]) for name in models]),
    ]
    return regression_table(models, shapley, header)


# The weights table: its columns, and the headers of the item groups in the 29-item panel
METHODS = ["CBI", "Constrained LS", "Unconstrained LS"]
GROUP_HEADERS = {
    BENEFIT_INDICATORS[0]: "Positive effects",
    B2_PARTS[0]: "Usefulness by household activity category",
    HARM_INDICATORS[0]: "Negative effects",
}
# The index's three parts, in the weights table
COMPONENT_LABELS = {
    "b1": r"Positive effects ($P_i$)",
    "b2": r"Usefulness ($U_i$)",
    "h": r"Negative effects ($N_i$)",
}


def element_label(element):
    """Table label of an index element: an effect, a category's usefulness, or a part of the index.

    Args:
        element: An index_elements column (benefit_*, harm_*, b2_<category>, b1, b2 or h).

    Returns:
        The label, as LaTeX.
    """
    if element in COMPONENT_LABELS:
        return COMPONENT_LABELS[element]
    if element.startswith("b2_"):
        return category_label(element.removeprefix("b2_"))
    return effect_label(element)


def table_gdpb_weights():
    """The index weights that best match the GDP-B valuation, and their fit.

    Reads gdpb_weights.csv (level, element and a weight per METHODS column) and
    gdpb_weights_fit.csv (level, measure, n and the correlation per method, in and out of
    sample). One panel per level, the 29-item panel with headers for its item groups.

    Returns:
        The table's LaTeX lines, or None if either CSV is missing (run_gdpb_validation.py needs
        the proprietary GDP-B export).
    """
    if not (
        io.exists(SECTION, "gdpb_weights") and io.exists(SECTION, "gdpb_weights_fit")
    ):
        return None  # run_gdpb_validation.py has not been run (it needs the proprietary GDP-B export)
    weights, fit = read("gdpb_weights"), read("gdpb_weights_fit")
    header = [
        latex.numbered_header(3),
        latex.row("", [latex.label(m) for m in METHODS]),
    ]
    panels = []
    for p, level in enumerate(pd.unique(weights["level"])):
        blocks = [
            [rf"\multicolumn{{4}}{{l}}{{\textbf{{Panel {'AB'[p]}. {level}}}}} \\"]
        ]
        for row in weights[weights["level"] == level].to_dict("records"):
            if level != "3 components" and row["element"] in GROUP_HEADERS:
                blocks.append([latex.section_header(GROUP_HEADERS[row["element"]], 4)])
            blocks[-1].append(
                latex.row(
                    rf"\quad {element_label(row['element'])}",
                    [latex.number(row[m]) for m in METHODS],
                )
            )
        level_fit = fit[fit["level"] == level].set_index("measure")
        blocks.append(
            [
                latex.row(
                    rf"\quad \textit{{Corr.\ of fitted values with GDP-B, {measure}}}",
                    [f"{level_fit.loc[measure, m]:.3f}" for m in METHODS],
                )
                for measure in ["in sample", "out of sample"]
            ]
        )
        panels.append(blocks)
    n = int(fit["n"].iloc[0])
    return latex.tabular(
        3, header, [*panels, [[latex.row("Observations", [latex.count(n)] * 3)]]]
    )


def table_gdpb_regression():
    """The main specification with the CBI weights and with the GDP-B-matched weights.

    Reads gdpb_regression_coefficients.csv and gdpb_regression_fit.csv.

    Returns:
        The table's LaTeX lines, or None if either CSV is missing.
    """
    if not (
        io.exists(SECTION, "gdpb_regression_coefficients")
        and io.exists(SECTION, "gdpb_regression_fit")
    ):
        return None  # run_gdpb_validation.py has not been run
    models, shapley = read_regressions("gdpb_regression")
    header = [
        latex.numbered_header(len(models)),
        latex.row(
            "",
            [latex.label(text) for text in ["CBI", "Constrained LS", "Constrained LS"]],
        ),
        latex.row(
            "",
            [
                latex.label(text)
                for text in ["(baseline weights)", "3 components", "29 items"]
            ],
        ),
    ]
    return regression_table(models, shapley, header)


TABLES = [
    ("tab_summary_statistics", table_summary_statistics),
    ("tab_main_specification", table_main_specification),
    ("tab_what_ai_replaces", table_what_ai_replaces),
    ("tab_new_activity", table_new_activity),
    ("tab_substitution_regressions", table_substitution_regressions),
    ("tab_intensive_extensive_margins", table_intensive_extensive_margins),
    ("tab_time_x_categories", table_time_x_categories),
    ("tab_effects_reweighted", table_effects_reweighted),
    ("tab_index_weights_main_specification", table_index_weights_main_specification),
    ("tab_index_correlations", table_index_correlations),
    ("tab_gdpb_weights", table_gdpb_weights),
    ("tab_gdpb_regression", table_gdpb_regression),
]


def main(argv=None):
    """Write the TABLES.

    Args:
        argv: Command-line arguments: optional table stems to make only those (None reads
            sys.argv; no stems makes all).
    """
    io.build([], argv, tables=TABLES, section=SECTION)


if __name__ == "__main__":
    main()
