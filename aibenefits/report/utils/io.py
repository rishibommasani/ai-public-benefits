"""Reading the results CSVs the figures, tables and macros show, and saving them.

Report scripts read numbers only through load() (and load_processed() for the sample flow):
every number on a figure, in a LaTeX table or in a macro is a value of a CSV that a run_*
script wrote to outputs/results/<section>/. They write through build(), save(), save_table(),
build_macros() and save_text(): figures, with the shared terminology applied, go to
outputs/figures/<stem>.{pdf,png}; tables go to outputs/latex_tables/<section>/<stem>.tex (and
a Markdown copy beside it where a script writes one); the macros for the numbers in the text
go to outputs/latex_macros/<section>/numbers.tex, and outputs/latex_macros/numbers.tex inputs
every section's file.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from aibenefits.config import (
    FIGURES,
    LATEX_MACROS,
    LATEX_TABLES,
    PROCESSED,
    RESULTS,
    ROOT,
)
from aibenefits.report.utils import latex, style

FORMATS = ("pdf", "png")


def shown(path):
    """A path relative to the repository root when it is inside it, for messages.

    Args:
        path: A file or folder path (str or Path).

    Returns:
        The resolved path relative to ROOT if it is under ROOT, else the resolved absolute path.
    """
    path = Path(path).resolve()
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def save_text(text, path):
    """Write text (a string, or a list of lines joined by newlines) and print "[saved <path>]".

    Args:
        text: A string, written as is, or a list of lines, written with a final newline.
        path: The file to write; its folder is made if needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(text, str):
        text = "\n".join(text) + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"[saved {shown(path)}]")


def results_path(section, name):
    """The path of a section's results CSV, outputs/results/<section>/<name>.csv.

    Args:
        section: The section's folder under outputs/results/, e.g. "developers".
        name: The CSV's path under that folder, without ".csv"; it may include a subfolder
            ("substitutes/mcnemar").

    Returns:
        The CSV's Path (which may not exist).
    """
    return RESULTS / section / f"{name}.csv"


def load(section, name, relabel=None, **read_csv_kwargs):
    """Read one results CSV of a section.

    Args:
        section: The section's folder under outputs/results/, e.g. "developers".
        name: The CSV's path under outputs/results/<section>/, without ".csv".
        relabel: {column: function} applied to label columns, e.g. {"label": labels.category}.
        **read_csv_kwargs: Passed on to pandas.read_csv.

    Returns:
        The table, with the relabel functions applied to the non-missing values of their columns.

    Raises:
        FileNotFoundError: If the CSV has not been written (its run_* scripts have not been run).
    """
    path = results_path(section, name)
    if not path.exists():
        raise FileNotFoundError(
            f"{shown(path)} is missing: run the {section} run_* scripts first"
        )
    table = pd.read_csv(path, **read_csv_kwargs)
    for column, rename in (relabel or {}).items():
        table[column] = table[column].map(
            lambda v, f=rename: v if pd.isna(v) else f(str(v))
        )
    return table


def exists(section, name):
    """Whether a results CSV exists (for panels whose inputs are optional).

    Args:
        section: The section's folder under outputs/results/.
        name: The CSV's path under that folder, without ".csv".

    Returns:
        True if outputs/results/<section>/<name>.csv exists.
    """
    return results_path(section, name).exists()


def save(fig, stem):
    """Apply the shared terminology, align panel titles, and write outputs/figures/<stem>.{pdf,png}.

    The figure is saved with the tight bounding box unless it sets ``hai_tight = False``, in
    which case its own ``bbox_inches`` (the exact figure size) is used. The figure is closed
    afterwards and "[saved ...]" is printed.

    Args:
        fig: The matplotlib Figure to save.
        stem: The file name without extension.
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    style.relabel(fig)
    style.align_panel_titles(fig)
    for extension in FORMATS:
        path = FIGURES / f"{stem}.{extension}"
        if getattr(fig, "hai_tight", True):
            fig.savefig(path)
        else:
            fig.savefig(path, bbox_inches=fig.bbox_inches)  # the exact figure size
    plt.close(fig)
    print(f"[saved {shown(FIGURES / stem)}.{{{','.join(FORMATS)}}}]")


def save_table(text, stem, section):
    """Write a LaTeX table to outputs/latex_tables/<section>/<stem>.tex.

    Args:
        text: The LaTeX, as a string or a list of lines (save_text).
        stem: The file name without ".tex".
        section: The section's folder under outputs/latex_tables/.
    """
    save_text(text, LATEX_TABLES / section / f"{stem}.tex")


def build(figures, argv=None, *, tables=(), section=None):
    """Draw and save a report script's FIGURES and write its TABLES.

    Args:
        figures: A list of (stem, function); each function returns a figure.
        argv: Command-line arguments: optional stems to make only those (default: all).
        tables: A list of (stem, function); each function returns the LaTeX (a string or a
            list of lines), or None when its optional input CSVs are missing (then skipped).
        section: The section's folder under outputs/latex_tables/ (needed with tables).
    """
    parser = argparse.ArgumentParser(
        description="Draw figures into outputs/figures/ and write LaTeX tables into "
        "outputs/latex_tables/<section>/."
    )
    parser.add_argument(
        "only", nargs="*", help="figure or table stems to make (default: all)"
    )
    args = parser.parse_args(argv)
    unknown = set(args.only) - {stem for stem, _ in [*figures, *tables]}
    if unknown:
        parser.error(f"unknown figure(s) or table(s): {', '.join(sorted(unknown))}")
    style.apply()
    for stem, function in figures:
        if not args.only or stem in args.only:
            save(function(), stem)
    for stem, function in tables:
        if not args.only or stem in args.only:
            text = function()
            if text is None:
                print(
                    f"Skipping {stem}: its input CSVs are not in {shown(RESULTS / section)}"
                )
            else:
                save_table(text, stem, section)


# ---------------------------------------------------------------- macros for the numbers in the text
# A macro name: letters only (LaTeX command names cannot hold digits)
MACRO_NAME = re.compile(r"[A-Za-z]+")
# A \newcommand line of a macros file
NEWCOMMAND = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}")


def load_processed(name):
    """Read a CSV that the sample construction wrote to data/processed/<version>/.

    Args:
        name: The CSV's name without ".csv", e.g. "sample_flow".

    Returns:
        The table.

    Raises:
        FileNotFoundError: If the samples have not been built (scripts/build_samples.sh).
    """
    path = PROCESSED / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{shown(path)} is missing: run scripts/build_samples.sh first"
        )
    return pd.read_csv(path)


def row(table, **where):
    """The one row where the given columns hold the given values.

    Args:
        table: A results table.
        **where: {column: value} that pick the row, e.g. key="saved_time".

    Returns:
        The row, as a Series.

    Raises:
        ValueError: If no row or more than one row matches.
    """
    rows = table
    for key, value in where.items():
        rows = rows[rows[key] == value]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} rows match {where} (one expected)")
    return rows.iloc[0]


def cell(table, column, **where):
    """The one value of a column in the row where the given columns hold the given values.

    Args:
        table: A results table.
        column: The column to read.
        **where: {column: value} that pick the row, e.g. key="saved_time".

    Returns:
        The value.

    Raises:
        ValueError: If no row or more than one row matches.
    """
    return row(table, **where)[column]


def interval_rows(name, suffix, estimate, ci_lo, ci_hi, description):
    """An estimate and its 95% interval as two macro rows.

    Args:
        name: The start of the macro names.
        suffix: What the estimate is, ending its macro's name: Coef, OR or Diff.
        estimate: The estimate.
        ci_lo: The interval's lower bound.
        ci_hi: Its upper bound.
        description: What the estimate is, for the comment.

    Returns:
        Two (macro name, value, description) rows: {name}{suffix} and {name}CI.
    """
    return [
        (f"{name}{suffix}", latex.text_number(estimate), description),
        (f"{name}CI", latex.text_interval(ci_lo, ci_hi), "95% CI"),
    ]


def as_numbers(table):
    """A numbers table (name, value, description) as {name: value}.

    Args:
        table: A numbers_<script>.csv table.

    Returns:
        A dict from name to value.
    """
    return dict(zip(table["name"], table["value"]))


def numbers(section, script):
    """The numbers a run_* script's quoted_numbers section saved, as {name: value}.

    Args:
        section: The section's folder under outputs/results/.
        script: The run file's name without "run_", e.g. "cbi" for run_cbi.py.

    Returns:
        A dict from name to value (as_numbers), read from numbers_<script>.csv.

    Raises:
        FileNotFoundError: If the CSV has not been written.
    """
    return as_numbers(load(section, f"numbers_{script}"))


def defined_macros(path):
    """The names of the macros a macros file defines.

    Args:
        path: A numbers.tex file.

    Returns:
        The macro names, in file order.
    """
    return NEWCOMMAND.findall(Path(path).read_text(encoding="utf-8"))


def save_macro_index():
    """Write outputs/latex_macros/numbers.tex, which inputs every section's numbers.tex.

    The paths are under \\numbersdir (default latex_macros/, the folder copied into the
    manuscript's root); redefine it before \\input to put the folder elsewhere.
    """
    sections = sorted(path.parent.name for path in LATEX_MACROS.glob("*/numbers.tex"))
    lines = [
        "% The macros for the numbers in the text: \\input{latex_macros/numbers} once in the preamble.",
        "% Made by aibenefits/report/utils/io.py, one \\input per section.",
        r"\providecommand{\numbersdir}{latex_macros/}",
        *[rf"\input{{\numbersdir {section}/numbers}}" for section in sections],
    ]
    save_text(lines, LATEX_MACROS / "numbers.tex")


def save_macros(blocks, section):
    """Write a section's macros to outputs/latex_macros/<section>/numbers.tex, then the index.

    Args:
        blocks: (heading, rows) pairs, each row a (macro name, value, description) triple.
        section: The section's folder under outputs/latex_macros/.

    Raises:
        ValueError: If a macro name is not letters only, or is defined twice in this section or
            also by another section's file.
    """
    names = [name for _, rows in blocks for name, _, _ in rows]
    bad = [name for name in names if not MACRO_NAME.fullmatch(name)]
    repeated = sorted({name for name in names if names.count(name) > 1})
    elsewhere = sorted(
        set(names)
        & {
            name
            for path in LATEX_MACROS.glob("*/numbers.tex")
            if path.parent.name != section
            for name in defined_macros(path)
        }
    )
    for problem, found in [
        ("not letters only", bad),
        ("defined twice", repeated),
        ("defined by another section", elsewhere),
    ]:
        if found:
            raise ValueError(f"macro names {problem}: {', '.join(found)}")
    lines = [
        f"% The numbers in the text: {section}.",
        f"% Made by aibenefits/report/latex_macros/{section}.py.",
        "",
    ]
    for heading, rows in blocks:
        lines += [f"% --- {heading}", *latex.macro_lines(rows), ""]
    save_text(lines[:-1], LATEX_MACROS / section / "numbers.tex")
    save_macro_index()


def build_macros(blocks, section):
    """Build a macros script's BLOCKS and write them (save_macros).

    Args:
        blocks: Functions, each returning (heading, rows), or None when its optional input
            CSVs are missing (then skipped).
        section: The section's folder under outputs/latex_macros/.
    """
    built = []
    for function in blocks:
        block = function()
        if block is None:
            print(
                f"Skipping {function.__name__}: its input CSVs are not in {shown(RESULTS / section)}"
            )
        else:
            built.append(block)
    save_macros(built, section)
