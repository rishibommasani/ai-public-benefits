"""Formatting numbers, labels and table rows for LaTeX output.

Every table the report scripts write follows one set of conventions, which the helpers below
carry:

- The file is a bare booktabs tabular, `l` then one `c` per data column; the paper's table
  float adds the caption (with the notes), the size and the \\label.
- \\toprule, the header rows (a \\cmidrule(lr) under every spanned header), \\midrule, the body,
  \\bottomrule, each on its own line (tabular()). The body is made of sections, separated by
  \\midrule, and each section of blocks, separated by \\addlinespace; there are no blank lines.
- A block starts with an italic header (section_header(), or \\textit{} as the first cell when the
  header row carries cells), its rows indented with \\quad; a categorical regressor's header names
  its reference level, "(ref. X)" (reference()).
- Labels are the figures' names (label(): the terminology io.save applies to figure text, after
  labels.category/effect/alternative/chatbot for those things), and sample sizes "n = 1853"
  (labels.count_style), as in the figure legends.
- Numbers: a text-mode minus "$-$"; estimates to 3 decimals, a regression coefficient with its
  stars over its standard error in parentheses, an odds ratio as "1.234 [0.567, 2.345]";
  differences signed (+1.2, $-$1.2); counts without thousands separator; p- and q-values to 3
  decimals, "$<$0.001" below 0.001; "---" where a cell does not apply.

The macros for the numbers in the text (aibenefits/report/latex_macros/) use the text_* helpers:
values that work in text and in math mode ("\\ensuremath{-}0.12", "1{,}853",
"\\ensuremath{q < 0.001}"), written by macro_lines.
"""

import math

from aibenefits.report.utils import style
from aibenefits.report.utils.labels import count_style

# Significance stars for regression tables, as in the manuscript's table captions:
# *** p < 0.01, ** p < 0.05, * p < 0.10. (The figures keep their own stars, style.stars.)
TABLE_STARS = ((0.01, "$^{***}$"), (0.05, "$^{**}$"), (0.10, "$^{*}$"))
# A cell that does not apply (a test not run, a column without the row's statistic)
NOT_APPLICABLE = "---"


def stars(p):
    """The stars for a p-value (TABLE_STARS).

    Args:
        p: The p-value (or q-value).

    Returns:
        The stars of the strictest threshold p is below, or "" if it is below none.
    """
    for threshold, mark in TABLE_STARS:
        if p < threshold:
            return mark
    return ""


def number(x, digits=3):
    """A coefficient for a table: "0.123" or "$-$0.123".

    A value that rounds to zero is "0.000", never "$-$0.000".

    Args:
        x: The number.
        digits: Decimal places.

    Returns:
        The number as text, with a LaTeX minus sign.
    """
    x = 0.0 if abs(x) < 0.5 * 10**-digits else x
    return f"{x:.{digits}f}".replace("-", "$-$")


def decimal(value, digits=2):
    """A number for the text: "0.28" or "$-$0.11".

    A negative number is never shown as -0.00: it gets more digits instead
    (-0.0006 -> "$-$0.001").

    Args:
        value: The number.
        digits: Decimal places (the least shown).

    Returns:
        The number as text, with a LaTeX minus sign.
    """
    text = f"{value:.{digits}f}"
    while value < 0 and float(text) == 0:
        digits += 1
        text = f"{value:.{digits}f}"
    return text.replace("-", "$-$")


def signed(value, digits=1):
    """A difference with its sign: "+1.2", "$-$1.2", or "0.0" when it rounds to zero.

    Args:
        value: The difference.
        digits: Decimal places.

    Returns:
        The difference as text, with a LaTeX minus sign.
    """
    text = f"{abs(value):.{digits}f}"
    if float(text) == 0:
        return text
    return ("+" if value > 0 else "$-$") + text


def percent(share, digits=0):
    """A share (0-1) as a percentage, without the % sign.

    Args:
        share: The share, 0 to 1.
        digits: Decimal places.

    Returns:
        The percentage as text, e.g. "28" for 0.281.
    """
    return f"{100 * share:.{digits}f}"


def count(n):
    """A count for a table, without thousands separator (as the figures write sample sizes).

    Args:
        n: The count.

    Returns:
        The count as text, e.g. "1707".
    """
    return f"{int(n)}"


def p_text(p, letter="p"):
    """A p-value for the text: "$p < 0.001$" or "$p = 0.012$".

    Args:
        p: The p-value.
        letter: The symbol shown, e.g. "q" for a q-value.

    Returns:
        The p-value in math mode, to three decimals.
    """
    return f"${letter} < 0.001$" if p < 0.001 else f"${letter} = {p:.3f}$"


def q_cell(q):
    """A p- or q-value cell: "0.012", "$<$0.001", or "---" if missing.

    Args:
        q: The value, or None/NaN if the test was not run.

    Returns:
        The cell text.
    """
    if q is None or (isinstance(q, float) and math.isnan(q)):
        return NOT_APPLICABLE
    return "$<$0.001" if q < 0.001 else f"{q:.3f}"


def interval_cell(estimate, low, high, digits=3):
    """An estimate with its 95% interval: "1.234 [0.567, 2.345]".

    Args:
        estimate: The estimate (an odds ratio or a difference).
        low: The interval's lower bound.
        high: The interval's upper bound.
        digits: Decimal places.

    Returns:
        The cell text.
    """
    return f"{number(estimate, digits)} [{number(low, digits)}, {number(high, digits)}]"


def escape(text):
    """Escape LaTeX special characters, and turn en and em dashes and minus signs into LaTeX.

    Args:
        text: Plain text.

    Returns:
        The text with $ % & # _ escaped, and – — − written --, --- and $-$.
    """
    for a, b in (
        ("$", r"\$"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("–", "--"),
        ("—", "---"),
        ("−", "$-$"),
    ):
        text = text.replace(a, b)
    return text


def label(text):
    """A table label in the figures' words, as LaTeX.

    The figure terminology (style.terminology, which io.save applies to every figure text) and
    the figures' sample-size style (labels.count_style) are applied, then the text is escaped.

    Args:
        text: The label, as plain text (en dashes as "–").

    Returns:
        The label as LaTeX.
    """
    return escape(count_style(style.terminology(text)))


def reference(name, level):
    """A categorical regressor's block header, as the figures write it: "Age (ref. 18–34)".

    Args:
        name: The regressor's name.
        level: Its reference level.

    Returns:
        The header, as plain text (pass it to label()).
    """
    return f"{name} (ref. {level})"


def row(label_cell, cells):
    """One tabular row: "label & cell & cell \\\\".

    Args:
        label_cell: The row's first cell.
        cells: The other cells, as text.

    Returns:
        The row, ending in \\\\.
    """
    return " & ".join([label_cell, *cells]) + r" \\"


def section_header(text, n_columns):
    """An italic header spanning the table: \\multicolumn{n}{l}{\\textit{text}} \\\\.

    Args:
        text: The header text, as LaTeX.
        n_columns: The number of columns it spans.

    Returns:
        The header row.
    """
    return rf"\multicolumn{{{n_columns}}}{{l}}{{\textit{{{text}}}}} \\"


def numbered_header(n):
    """A header row of numbered model columns: & (1) & (2) & ... & (n) \\\\.

    Args:
        n: The number of model columns.

    Returns:
        The LaTeX line.
    """
    return row("", [f"({i})" for i in range(1, n + 1)])


def spanned_header(headers, width, first=2):
    """A header row with each label spanning `width` columns, and its cmidrules.

    The columns before `first` (the row labels) are left blank.

    Args:
        headers: The labels (LaTeX), in column order.
        width: The number of columns each label spans, or a list of one width per label.
        first: The first spanned column (1-based).

    Returns:
        A list of two lines: the header row and the cmidrules.
    """
    widths = [width] * len(headers) if isinstance(width, int) else list(width)
    heads = [
        rf"\multicolumn{{{w}}}{{c}}{{{text}}}" if w > 1 else text
        for text, w in zip(headers, widths)
    ]
    starts = [first + sum(widths[:i]) for i in range(len(widths))]
    rules = [
        rf"\cmidrule(lr){{{start}-{start + w - 1}}}" for start, w in zip(starts, widths)
    ]
    return [" & " * (first - 2) + row("", heads), " ".join(rules)]


def coefficient_rows(models, name, label_text, indent=True):
    """Two table rows: the coefficients with stars, then the standard errors in parentheses.

    A model that does not have the regressor gets blank cells.

    Args:
        models: The models, in column order: dicts with "estimate", "se" and "p", each
            {term: value}.
        name: The regressor's term name.
        label_text: The row label (LaTeX).
        indent: Indent the label with \\quad (a row inside a block).

    Returns:
        The two LaTeX lines.
    """
    coefficients, standard_errors = [], []
    for model in models:
        if name in model["estimate"]:
            coefficients.append(
                number(model["estimate"][name]) + stars(model["p"][name])
            )
            standard_errors.append(f"({model['se'][name]:.3f})")
        else:
            coefficients.append("")
            standard_errors.append("")
    return [
        row(rf"\quad {label_text}" if indent else label_text, coefficients),
        row("", standard_errors),
    ]


def wald_row(label_text, tests, indent=True):
    """Two table rows of Wald tests: chi2(df) = s, with [p = ...] below it; blank where not run.

    A test given with a q-value, (statistic, df, p, q), shows [p = ..., q = ...].

    Args:
        label_text: The row label (LaTeX).
        tests: One entry per model column: (statistic, df, p) or (statistic, df, p, q), or None
            where the test was not run.
        indent: Indent the label with \\quad (a row inside a block).

    Returns:
        The two LaTeX lines.
    """
    statistics, p_values = [], []
    for test in tests:
        if test is None:
            statistics.append("")
            p_values.append("")
        else:
            statistic, df, p, *q = test
            statistics.append(rf"$\chi^2({int(df)}) = {statistic:.1f}$")
            p_values.append(f"[{p_text(p)}" + (f", {p_text(q[0], 'q')}]" if q else "]"))
    return [
        row(rf"\quad {label_text}" if indent else label_text, statistics),
        row("", p_values),
    ]


def observations_row(models):
    """The "Observations" row, from {"n": ...} per model.

    Args:
        models: One dict per column, each with "n".

    Returns:
        The row.
    """
    return row("Observations", [count(model["n"]) for model in models])


def r_squared_row(models):
    """The "$R^2$" row, from {"r2": ...} per model.

    Args:
        models: One dict per column, each with "r2".

    Returns:
        The row, the R^2 to three decimals.
    """
    return row("$R^2$", [f"{model['r2']:.3f}" for model in models])


def tabular(n_columns, header, sections, label_columns=1):
    """A whole table: the tabular, its rules, and the spacing between blocks.

    Args:
        n_columns: The number of data columns (after the label columns).
        header: The header lines, between \\toprule and \\midrule.
        sections: The body: a list of sections (separated by \\midrule), each a list of blocks
            (separated by \\addlinespace), each a list of lines. Empty blocks and sections are
            left out.
        label_columns: The number of text columns on the left (l), before the data (c).

    Returns:
        The table's LaTeX lines.
    """
    lines = [
        rf"\begin{{tabular}}{{{'l' * label_columns}{'c' * n_columns}}}",
        r"\toprule",
        *header,
        r"\midrule",
    ]
    sections = [[block for block in section if block] for section in sections]
    for s, section in enumerate(section for section in sections if section):
        if s:
            lines.append(r"\midrule")
        for b, block in enumerate(section):
            if b:
                lines.append(r"\addlinespace")
            lines += block
    lines += [r"\bottomrule", r"\end{tabular}"]
    return lines


def macro_lines(rows):
    """\\newcommand lines for numbers quoted in the text, each with an aligned comment.

    Args:
        rows: (macro name, value, description) triples.

    Returns:
        One line per row: "\\newcommand{\\Name}{value}  % description", the comments
        aligned two spaces after the longest macro.
    """
    macros = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value, _ in rows]
    width = max(len(macro) for macro in macros) + 2
    return [
        macro.ljust(width) + f"% {description}"
        for macro, (_, _, description) in zip(macros, rows)
    ]


# ---------------------------------------------------------------- text macros
# A macro's value works in text and in math mode alike: the minus sign is \ensuremath{-}, the
# thousands separator {,}, and statistics are wrapped in \ensuremath{}. Values carry no unit:
# the text writes \%, pp or SD after the macro.
TEXT_MINUS = r"\ensuremath{-}"


def text_number(value, digits=2):
    """A number for a text macro: "0.28" or "\\ensuremath{-}0.11".

    A negative number is never shown as -0.00: it gets more digits instead (decimal()).

    Args:
        value: The number (a percentage is passed on its 0-100 scale).
        digits: Decimal places (the least shown).

    Returns:
        The number as text.
    """
    return decimal(value, digits).replace("$-$", TEXT_MINUS)


def text_signed(value, digits=1):
    """A difference with its sign for a text macro: "+1.2", "\\ensuremath{-}1.2", or "0.0".

    Args:
        value: The difference.
        digits: Decimal places.

    Returns:
        The difference as text.
    """
    return signed(value, digits).replace("$-$", TEXT_MINUS)


def text_count(n):
    """A count for a text macro, with a thousands separator that works in math mode: "1{,}853".

    Args:
        n: The count.

    Returns:
        The count as text.
    """
    return f"{int(round(n)):,}".replace(",", "{,}")


def text_floor(value, step=1):
    """A number rounded down to a multiple of step, for "at least x": "13" for 13.8, "50" for 58.0 and step 10.

    Args:
        value: The number (a percentage is passed on its 0-100 scale).
        step: Round down to a multiple of this whole number.

    Returns:
        The number as text.
    """
    return str(math.floor(value / step) * step)


def text_interval(low, high, digits=2):
    """A 95% interval for a text macro: "[0.09, 0.47]".

    Args:
        low: The lower bound.
        high: The upper bound.
        digits: Decimal places.

    Returns:
        The interval as text.
    """
    return f"[{text_number(low, digits)}, {text_number(high, digits)}]"


def text_p(p, letter="p", digits=3):
    """A p- or q-value for a text macro: "\\ensuremath{p < 0.001}" or "\\ensuremath{q = 0.012}".

    Args:
        p: The value.
        letter: The symbol shown.
        digits: Decimal places.

    Returns:
        The value as text.
    """
    threshold = 10**-digits
    if p < threshold:
        return rf"\ensuremath{{{letter} < {threshold:.{digits}f}}}"
    return rf"\ensuremath{{{letter} = {p:.{digits}f}}}"


def text_chi2(statistic, df, digits=1):
    """A chi-squared statistic for a text macro: "\\ensuremath{\\chi^2(5) = 107.1}".

    Args:
        statistic: The statistic.
        df: Its degrees of freedom.
        digits: Decimal places.

    Returns:
        The statistic as text.
    """
    return rf"\ensuremath{{\chi^2({int(df)}) = {statistic:.{digits}f}}}"


def text_f(statistic, df, df_residual, digits=1):
    """An F statistic for a text macro: "\\ensuremath{F(6, 1677) = 19.9}".

    Args:
        statistic: The statistic.
        df: The numerator degrees of freedom.
        df_residual: The denominator degrees of freedom.
        digits: Decimal places.

    Returns:
        The statistic as text.
    """
    return rf"\ensuremath{{F({int(df)}, {int(df_residual)}) = {statistic:.{digits}f}}}"


def camel(name):
    """A key as part of a macro name.

    Args:
        name: A column name, key or codebook stem.

    Returns:
        The name in CamelCase: paid_product -> PaidProduct, JOB_SEARCH -> JobSearch.
    """
    return "".join(part.title() for part in name.split("_"))
