"""Lapsed users compared with current users: LaTeX table.

The table (outputs/latex_tables/lapsed_users/) reads consistent_vs_all (run_consistent_lapsed.py):

    tab_consistent_lapsed   lapsed vs current users on the main measures, for all lapsed users and
                            for the consistent lapsed users: the two groups' shares or means, the
                            adjusted odds ratio or difference [95% CI], and its BH q

Labels shared with the figures are imported from figures/lapsed_users.py.

Run, from the repo root, after run_consistent_lapsed.py:
    uv run python -m aibenefits.report.latex_tables.lapsed_users [STEM ...]
"""

from aibenefits.analysis.lapsed_users.run_consistent_lapsed import MAIN_COMPARISONS
from aibenefits.report.figures.lapsed_users import (
    MEASURE_LABELS,
    PROFILE_ROWS,
)
from aibenefits.report.utils import io, labels, latex

SECTION = "lapsed_users"


# ---------------------------------------------------------------- consistent lapsed users
# Table: lapsed vs current users, all lapsed and consistent lapsed users
# The labels are the figures': effects by labels.effect, breadth by PROFILE_ROWS, views by
# MEASURE_LABELS
PROFILE_LABELS = {
    variable: label for _, rows in PROFILE_ROWS.values() for variable, label in rows
}
# Each main comparison's shown label and kind, by its label in consistent_vs_all.csv
CONSISTENT_LABELS = {
    "Any benefit": (labels.effect("Any benefit"), "share"),
    "Number of benefits (0-8)": (
        labels.effect("Average number of benefits") + " (0–8)",
        "mean",
    ),
    "Number of harms (0-11)": (
        labels.effect("Average number of negative effects") + " (0–11)",
        "mean",
    ),
    "Spent more time than I intended using it": (
        labels.effect("Spent more time than I intended using it"),
        "share",
    ),
    "Felt worse about myself after interacting with it": (
        labels.effect("Felt worse about myself after interacting with it"),
        "share",
    ),
    "Regularly uses a second chatbot": (PROFILE_LABELS["second_chatbot"], "breadth"),
    "3+ personal-use domains": (PROFILE_LABELS["domains_3plus"], "breadth"),
    "Uses chatbot for work": (PROFILE_LABELS["work_use"], "breadth"),
    "Has used chatbots 1+ year": (PROFILE_LABELS["tenure_1y"], "breadth"),
    "Chatbot use is currently positive for them": (
        MEASURE_LABELS["positive_now"].replace("\\n", " "),
        "sentiment",
    ),
    "Expects chatbots to be positive over next 3 years": (
        MEASURE_LABELS["positive_future"].replace("\\n", " "),
        "sentiment",
    ),
}
# The rows, in the order of run_consistent_lapsed.MAIN_COMPARISONS (the comparisons the text
# sums up): (analysis, label in consistent_vs_all.csv, shown label, kind)
CONSISTENT_ROWS = [
    (analysis, item, *CONSISTENT_LABELS[item])
    for analysis, item in (
        (analysis, stat.split(" | ")[0]) for analysis, stat in MAIN_COMPARISONS
    )
]
# The statistics of each kind of row: (lapsed, current, estimate, CI low, CI high, q); the
# sentiment rows are Model 1 (demographics only), as the other rows
CONSISTENT_STATISTICS = {
    "share": ("lapsed %", "current %", "aOR", "CI lo", "CI hi", "q adj"),
    "mean": ("lapsed mean", "current mean", "adj diff", "CI lo", "CI hi", "q adj"),
    "breadth": ("lapsed", "current", "aOR", "CI lo", "CI hi", "q adj"),
    "sentiment": ("lapsed %", "current %", "aOR M1", "M1 CI lo", "M1 CI hi", "q M1"),
}
# The two comparisons: (value column of consistent_vs_all.csv, group label)
CONSISTENT_RUNS = [
    ("value_all", "All lapsed users"),
    ("value_consistent", "Consistent lapsed users"),
]


def table_consistent_lapsed():
    """Lapsed vs current users on the main measures, with all and with consistent lapsed users.

    Reads consistent_vs_all (analysis, stat "<label> | <statistic>", value_all, value_consistent):
    for each run, the lapsed and current users' share (%) or mean, the adjusted odds ratio
    (shares) or difference (means) [95% CI], and its q.

    Returns:
        The table's LaTeX lines.
    """
    table = io.load(SECTION, "consistent_vs_all").set_index(["analysis", "stat"])
    groups = [
        latex.label(f"{name} (n = {int(table.loc[('sample', 'n lapsed'), column])})")
        for column, name in CONSISTENT_RUNS
    ]
    header = [
        *latex.spanned_header(groups, 3),
        latex.row(
            "",
            ["Lapsed vs current", r"aOR or adj.\ diff.\ [95\% CI]", "$q$"]
            * len(CONSISTENT_RUNS),
        ),
    ]
    rows = []
    for analysis, item, label, kind in CONSISTENT_ROWS:
        lapsed, current, estimate, low, high, q = CONSISTENT_STATISTICS[kind]
        cells = []
        for column, _ in CONSISTENT_RUNS:
            value = {
                stat: table.loc[(analysis, f"{item} | {stat}"), column]
                for stat in (lapsed, current, estimate, low, high, q)
            }
            if kind == "mean":
                groups_cell = f"{value[lapsed]:.1f} vs {value[current]:.1f}"
            else:
                groups_cell = rf"{value[lapsed]:.0f}\% vs {value[current]:.0f}\%"
            cells += [
                groups_cell,
                latex.interval_cell(value[estimate], value[low], value[high]),
                latex.q_cell(value[q]),
            ]
        rows.append(latex.row(latex.label(label), cells))
    return latex.tabular(3 * len(CONSISTENT_RUNS), header, [[rows]])


TABLES = [
    ("tab_consistent_lapsed", table_consistent_lapsed),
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
