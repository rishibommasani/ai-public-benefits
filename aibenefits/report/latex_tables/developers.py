"""Users compared by their most-used chatbot: LaTeX tables.

Tables (outputs/latex_tables/developers/):

    tab_characteristics_by_chatbot   profile_by_chatbot, chatbot_sizes, adoption_funnel
        Demographics, usage, reported outcomes and adoption by most-used chatbot, with the BH q
        of the test of equality across the three chatbots
    tab_benefits_by_chatbot          benefits_regression
        The benefits index (main specification, three nested models) and its three parts on
        the chatbot indicators (vs ChatGPT), with the chatbot test

Every number comes from outputs/results/developers/, written by
aibenefits.analysis.developers.run_compare_chatbots. Labels shared with the figures are imported
from figures/developers.py.

Run, from the repo root, after run_compare_chatbots.py:
    uv run python -m aibenefits.report.latex_tables.developers [STEM ...]
"""

from aibenefits.analysis.developers.data import DEV_MAIN
from aibenefits.report.figures.developers import (
    PROFILE_ROWS,
    STAGES,
)
from aibenefits.report.utils import io, labels, latex

SECTION = "developers"


# Characteristics table: panels, and their rows (measure in profile_by_chatbot.csv, label,
# kind: a share in percent, or a mean with its decimals); labels as in the profile figure
CHARACTERISTIC_PANELS = {
    "demographics": "Demographic characteristics",
    "usage": "Usage patterns",
    "outcomes": "Reported outcomes",
}
PROFILE_LABELS = {measure: label for _, measure, label in PROFILE_ROWS}
CHARACTERISTIC_ROWS = {
    "demographics": [
        ("Age 18-34", PROFILE_LABELS["Age 18-34"], "share"),
        ("Age 55+", PROFILE_LABELS["Age 55+"], "share"),
        ("Male", PROFILE_LABELS["Male"], "share"),
        ("Bachelor's+", PROFILE_LABELS["Bachelor's+"], "share"),
        ("Income $100k+", "Household income $100k+", "share"),
        ("Black", "Black", "share"),
        ("Hispanic", "Hispanic", "share"),
        ("Republican", PROFILE_LABELS["Republican"], "share"),
        ("Democrat", "Democrat", "share"),
        ("Computer occupation", PROFILE_LABELS["Computer occupation"], "share"),
    ],
    "usage": [
        ("Using chatbots 2+ years", PROFILE_LABELS["Using chatbots 2+ years"], "share"),
        ("Uses daily or more", PROFILE_LABELS["Uses daily or more"], "share"),
        ("3+ hours a week", PROFILE_LABELS["3+ hours a week"], "share"),
        ("Hours per week (bin midpoints)", "Hours per week", 1),
        ("Chatbots used in past month", "Chatbots used in past month", 1),
        (
            "Regularly uses a second chatbot",
            PROFILE_LABELS["Regularly uses a second chatbot"],
            "share",
        ),
        ("Pays personally", PROFILE_LABELS["Pays personally"], "share"),
        ("Has paid access (any payer)", "Has paid access (any payer)", "share"),
        ("Employer pays", PROFILE_LABELS["Employer pays"], "share"),
        ("Uses it for work", labels.COVARIATES["work_use"], "share"),
        (
            "Uses it for work frequently",
            PROFILE_LABELS["Uses it for work frequently"],
            "share",
        ),
        ("Personal-use domains (of 10)", "Personal-use domains (of 10)", 1),
    ],
    "outcomes": [
        ("Positive effects (of 8)", "Positive effects (of 8)", 1),
        ("Usefulness, mean (0-4)", "Usefulness (0–4)", 2),
        ("Negative effects (of 11)", "Negative effects (of 11)", 1),
        ("Benefits index (CBI)", "Benefits index (−1 to 1)", 2),
        ("Net positive for them today", "Chatbot use currently net positive", "share"),
        ("Expects net positive in 3 years", "Expects net positive in 3 years", "share"),
    ],
}
ADOPTION_PANEL = "Adoption (share of all respondents)"
# The funnel stages of the adoption panel (the STAGES of the figure but the last, most used and
# pays personally)
ADOPTION_STAGES = ["aware", "tried", "used_past_month", "most_used"]
# The benefits table's outcomes, in column order: (outcome in benefits_regression.csv, header)
BENEFIT_OUTCOMES = [
    ("CBI (SD)", "Benefits index (SD)"),
    ("Positive effects (0-8)", "Positive effects (0–8)"),
    ("Usefulness (0-4)", "Usefulness (0–4)"),
    ("Harms (0-11)", "Negative effects (0–11)"),
]
# Its control blocks, and the first specification (spec column) that includes each
BENEFIT_CONTROLS = [
    ("Demographics", 1),
    ("Usage characteristics", 2),
    ("Household activity categories", 3),
]


def _chatbot_header():
    """The two header rows of the characteristics table: the chatbots and their core-sample n.

    Reads chatbot_sizes (dev, n).

    Returns:
        The LaTeX lines.
    """
    n = io.load(SECTION, "chatbot_sizes").set_index("dev").n
    groups = DEV_MAIN + ["All"]
    return [
        latex.row("", groups + ["$q$"]),
        latex.row("", [latex.label(f"(n = {n[g]})") for g in groups] + [""]),
    ]


def table_characteristics_by_chatbot():
    """Demographics, usage, reported outcomes and adoption by most-used chatbot.

    Reads profile_by_chatbot (measure, a column per chatbot and All, q) for the rows of
    CHARACTERISTIC_ROWS, and adoption_funnel (dev and the STAGES columns) for the adoption panel,
    whose shares are of all respondents (no All column or test).

    Returns:
        The table's LaTeX lines.
    """
    profile = io.load(SECTION, "profile_by_chatbot").set_index("measure")
    funnel = io.load(SECTION, "adoption_funnel").set_index("dev")
    n_columns = len(DEV_MAIN) + 2
    blocks = []
    for panel, title in CHARACTERISTIC_PANELS.items():
        block = [latex.section_header(title, n_columns + 1)]
        for measure, label, kind in CHARACTERISTIC_ROWS[panel]:
            r = profile.loc[measure]
            if kind == "share":
                label, cells = (
                    f"{label} (%)",
                    [latex.percent(r[g]) for g in DEV_MAIN + ["All"]],
                )
            else:
                cells = [latex.decimal(r[g], kind) for g in DEV_MAIN + ["All"]]
            block.append(
                latex.row(
                    rf"\quad {latex.label(label)}", cells + [latex.q_cell(r["q"])]
                )
            )
        blocks.append(block)
    adoption = [latex.section_header(ADOPTION_PANEL, n_columns + 1)]
    for column, label in [
        (column, label) for column, label in STAGES if column in ADOPTION_STAGES
    ]:
        adoption.append(
            latex.row(
                rf"\quad {latex.label(f'{label} (%)')}",
                [latex.percent(funnel.loc[c, column]) for c in DEV_MAIN]
                + [latex.NOT_APPLICABLE] * 2,
            )
        )
    blocks.append(adoption)
    return latex.tabular(n_columns, _chatbot_header(), [blocks])


def table_benefits_by_chatbot():
    """The benefits outcomes on the chatbot indicators, vs ChatGPT users.

    Reads benefits_regression (col, outcome, spec, n, r2, focal_statistic, focal_df, focal_p,
    focal_q and chatbot=<name>_{estimate,se,p}): one column per regression, in col order.
    Coefficients over HC3 standard errors, with nominal-p stars (*** p < 0.01, ** p < 0.05,
    * p < 0.10); the chatbot test is the joint Wald test of Gemini and Claude, its q
    BH-corrected within the benefits analysis of estimates.csv (the benefit outcomes, the effect
    items, the product-vs-user tests and the substitution measures).

    Returns:
        The table's LaTeX lines.
    """
    reg = io.load(SECTION, "benefits_regression").sort_values("col")
    terms = [f"chatbot={c}" for c in DEV_MAIN[1:]]
    models = [
        {
            "estimate": {t: r[f"{t}_estimate"] for t in terms},
            "se": {t: r[f"{t}_se"] for t in terms},
            "p": {t: r[f"{t}_p"] for t in terms},
            "n": r["n"],
            "r2": r["r2"],
        }
        for _, r in reg.iterrows()
    ]
    width = (reg["outcome"] == BENEFIT_OUTCOMES[0][0]).sum()
    header = [
        latex.row(
            "",
            [rf"\multicolumn{{{width}}}{{c}}{{{latex.label(BENEFIT_OUTCOMES[0][1])}}}"]
            + [latex.label(title) for _, title in BENEFIT_OUTCOMES[1:]],
        ),
        rf"\cmidrule(lr){{2-{1 + width}}}",
        latex.numbered_header(len(models)),
    ]
    name = latex.reference(
        labels.COVARIATES["chatbot"], labels.reference_level("chatbot")
    )
    chatbots = [latex.section_header(latex.label(name), len(models) + 1)]
    for t in terms:
        chatbots += latex.coefficient_rows(models, t, latex.label(t.split("=", 1)[1]))
    controls = [
        latex.row(
            latex.label(block),
            ["Yes" if spec >= first else "No" for spec in reg["spec"]],
        )
        for block, first in BENEFIT_CONTROLS
    ]
    tests = latex.wald_row(
        "Chatbot test (Gemini, Claude)",
        [(r.focal_statistic, r.focal_df, r.focal_p) for r in reg.itertuples()],
        indent=False,
    )
    tests.append(latex.row("$q$", [latex.q_cell(q) for q in reg["focal_q"]]))
    fit = [latex.observations_row(models), latex.r_squared_row(models)]
    return latex.tabular(len(models), header, [[chatbots], [controls], [tests], [fit]])


TABLES = [
    ("tab_characteristics_by_chatbot", table_characteristics_by_chatbot),
    ("tab_benefits_by_chatbot", table_benefits_by_chatbot),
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
