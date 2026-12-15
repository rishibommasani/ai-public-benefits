"""Census comparison: the survey vs. US Census marginals table (age, gender, race, education).

Every number comes from outputs/results/census_comparison/marginals.csv, written by
aibenefits/analysis/census_comparison/run_marginals.py. The table has four columns: category,
survey %, US %, delta (pp), with one header row per block. It is written twice, to
outputs/latex_tables/census_comparison/:

    tab_marginals.tex    just the tabular, to be \\input inside a \\begin{table} wrapper in the paper
    tab_marginals.md     the same table in Markdown

Run, from the repo root, after run_marginals.py:
    uv run python -m aibenefits.report.latex_tables.census_comparison [STEM ...]
"""

import numpy as np

from aibenefits.config import LATEX_TABLES
from aibenefits.report.utils import io, latex
from aibenefits.report.utils.latex import NOT_APPLICABLE, signed

SECTION = "census_comparison"


def marginal_rows():
    """The table's rows, in order: each block's header row, then its categories.

    A header row is {"category": the block's label, "is_header": True}; a category row is
    a row of marginals.csv with "is_header": False.

    Returns:
        The list of row dicts.
    """
    table = io.load(SECTION, "marginals", float_precision="round_trip")
    rows = []
    for label, block in table.groupby("block_label", sort=False):
        rows.append({"category": label, "is_header": True})
        rows += [{**row, "is_header": False} for row in block.to_dict("records")]
    return rows


def pct_cell(p, tex=False):
    """A percentage to one decimal, or a dash if it is missing.

    Args:
        p: The percentage (None or NaN if missing).
        tex: Write the dash as LaTeX "---" (NOT_APPLICABLE) rather than an em dash.

    Returns:
        The percentage as text, e.g. "12.3".
    """
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return NOT_APPLICABLE if tex else "—"
    return f"{p:.1f}"


def delta_cell(d, tex=False):
    """A difference in percentage points, signed, to one decimal, or a dash if it is missing.

    A difference that rounds to zero is "0.0", with no sign (utils.latex.signed); the minus
    sign is "−" in Markdown and "$-$" in LaTeX.

    Args:
        d: The difference in percentage points (None or NaN if missing).
        tex: Write the minus sign and the dash for LaTeX ("$-$", "---").

    Returns:
        The difference as text, e.g. "+1.2".
    """
    if d is None or (isinstance(d, float) and np.isnan(d)):
        return NOT_APPLICABLE if tex else "—"
    return signed(d) if tex else signed(d).replace("$-$", "−")


def to_markdown(rows):
    """The table in Markdown, a bold row for each block's header.

    Args:
        rows: The rows of marginal_rows.

    Returns:
        The Markdown table, ending in a newline.
    """
    out = ["| Category | Survey (%) | US (%) | Δ (pp) |", "|---|---:|---:|---:|"]
    for r in rows:
        if r["is_header"]:
            out.append(f"| **{r['category']}** |  |  |  |")
        else:
            out.append(
                f"| {r['category']} | {pct_cell(r['survey_pct'])} | {pct_cell(r['us_pct'])} | {delta_cell(r['delta_pp'])} |"
            )
    return "\n".join(out) + "\n"


def to_latex(rows):
    """The table as a LaTeX tabular only, with no table environment, caption or label.

    The tabular is \\input into a \\begin{table} ... \\end{table} wrapper in the paper, like the
    other tables: one block per header row, its categories indented below it.

    Args:
        rows: The rows of marginal_rows.

    Returns:
        The table's LaTeX lines.
    """
    header = [latex.row("Category", [r"Survey (\%)", r"US (\%)", r"$\Delta$ (pp)"])]
    blocks = []
    for r in rows:
        if r["is_header"]:
            blocks.append([latex.section_header(latex.label(r["category"]), 4)])
        else:
            blocks[-1].append(
                latex.row(
                    rf"\quad {latex.label(r['category'])}",
                    [
                        pct_cell(r["survey_pct"], True),
                        pct_cell(r["us_pct"], True),
                        delta_cell(r["delta_pp"], True),
                    ],
                )
            )
    return latex.tabular(3, header, [blocks])


def table_marginals():
    """The marginals table, as LaTeX; its Markdown copy is written beside it.

    Returns:
        The table's LaTeX lines (to_latex), which io.build writes to tab_marginals.tex.
    """
    rows = marginal_rows()
    io.save_text(to_markdown(rows), LATEX_TABLES / SECTION / "tab_marginals.md")
    return to_latex(rows)


TABLES = [
    ("tab_marginals", table_marginals),
]


def main(argv=None):
    """Write the TABLES (the marginals table also as Markdown).

    Args:
        argv: Command-line arguments: optional table stems to make only those (None reads
            sys.argv; no stems makes all).
    """
    io.build([], argv, tables=TABLES, section=SECTION)


if __name__ == "__main__":
    main()
