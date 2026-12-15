"""Results tables and files: fits and tests (utils/stats.py) as rows with one set of columns.

Every results CSV uses the same column names:
  - A model term: term (the design column), variable and level (term split at "=", or the
    block a column belongs to), estimate (the coefficient of an OLS, the odds ratio of a
    logit or ordinal logit), se (on the model's scale: log odds for an odds ratio), ci_lo
    and ci_hi (95%, on the estimate's scale), p (nominal) and n (rows in the fit). A logit
    term adds n_set_aside, estimable, min_cell, is_sparse and note (the separation rule,
    utils/stats.py).
  - A test: test or variable, statistic, df, p, q (Benjamini-Hochberg, within the family
    the section's README names) and n; a term carrying its variable's joint-test q has it
    in q_joint.
  - A table with several models or tests per row prefixes these names with the model:
    m1_estimate, m1_p, raw_p, ...
  - A comparison of groups: <group>_pct (or <group>_mean), <group>_n and n_missing.
Each run file writes its results CSVs (no index); numbers_table holds the numbers quoted in the
text that are not a cell of one, written to numbers_<script>.csv.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

from aibenefits.analysis.utils.stats import MIN_CELL, level_name, min_cell, wilson

# The columns of an estimate in a wide table (prefixed)
ESTIMATE_KEYS = ("estimate", "se", "ci_lo", "ci_hi", "p")


# ---------------------------------------------------------------- model terms
def _is_odds(fit):
    """Whether a fit's estimates are reported as odds ratios.

    Args:
        fit: A fit from stats.fit_model.

    Returns:
        True for a binary or ordinal logit.
    """
    return isinstance(fit.model, (sm.Logit, OrderedModel))


def _is_logit(fit):
    """Whether a fit is a binary logit (with the separation rule's columns).

    Args:
        fit: A fit from stats.fit_model.

    Returns:
        A bool.
    """
    return isinstance(fit.model, sm.Logit)


def not_estimable_note(record):
    """The note of a reported term set aside for separation.

    Args:
        record: A set-aside record of stats.fit_logit.

    Returns:
        "not estimable: 0 of 17 reported".
    """
    return f"not estimable: {record['n_events']} of {record['n']} reported"


def separation_note(set_aside):
    """The note listing the set-aside levels that the analysis does not report, each once.

    Args:
        set_aside: Set-aside records of stats.fit_logit (of one or more fits).

    Returns:
        "set aside age=55+ (n=227, never reported)", joined by "; "; "" if there is none.
    """
    seen = dict.fromkeys(
        (r["term"], r["n"], r["n_events"]) for r in set_aside if not r["reported"]
    )
    return "; ".join(
        f"set aside {level_name(t)} (n={n}, {'always' if k == n else 'never'} reported)"
        for t, n, k in seen
    )


def set_aside_note(set_aside, rows=()):
    """The note of a results row: its terms' "not estimable" notes and the levels set aside.

    Args:
        set_aside: Set-aside records of stats.fit_logit (of one or more fits).
        rows: term_estimate dicts whose notes come first.

    Returns:
        The notes, each once, joined by "; "; "" if there is none.
    """
    notes = [row["note"] for row in rows] + [separation_note(list(set_aside))]
    return "; ".join(dict.fromkeys(filter(None, notes)))


def term_estimate(fit, term, set_aside=()):
    """One term's estimate, SE, 95% CI and p.

    Args:
        fit: A fit from stats.fit_model.
        term: A design column of the model.
        set_aside: The fit's set-aside records; a term among them is "not estimable".

    Returns:
        A dict: estimate, se, ci_lo, ci_hi and p; a logit term adds estimable, min_cell,
        is_sparse and note. A set-aside term has NaN estimates, min_cell 0 and the note
        "not estimable: k of n reported".
    """
    if hit := next((r for r in set_aside if r["term"] == term), None):
        return dict(
            estimate=np.nan,
            se=np.nan,
            ci_lo=np.nan,
            ci_hi=np.nan,
            p=np.nan,
            estimable=False,
            min_cell=0,
            is_sparse=True,
            note=not_estimable_note(hit),
        )
    lo, hi = fit.conf_int().loc[term]
    estimate = fit.params[term]
    if _is_odds(fit):
        estimate, lo, hi = np.exp(estimate), np.exp(lo), np.exp(hi)
    row = dict(
        estimate=float(estimate),
        se=float(fit.bse[term]),
        ci_lo=float(lo),
        ci_hi=float(hi),
        p=float(fit.pvalues[term]),
    )
    if _is_logit(fit):
        cell = min_cell(fit, term)
        row.update(
            estimable=True, min_cell=cell, is_sparse=bool(cell < MIN_CELL), note=""
        )
    return row


def _variable_and_level(term, groups):
    """The variable and level of a design column.

    Args:
        term: A design column.
        groups: {block: columns} of columns that enter as one variable.

    Returns:
        (variable, level): the block and the column for a column of a block; the two sides
        of "=" for a dummy; (term, None) otherwise.
    """
    for block, columns in groups.items():
        if term in columns:
            return block, term
    if "=" in term:
        variable, level = term.split("=", 1)
        return variable, level
    return term, None


def coefficient_table(fit, set_aside=(), terms=None, groups=None):
    """A fit's terms as one row each.

    Args:
        fit: A fit from stats.fit_model.
        set_aside: The fit's set-aside records (stats.fit_logit).
        terms: The terms, in order (default: every coefficient but the constant and an
            ordinal logit's cut points, then the reported set-aside terms). A set-aside term
            gets a "not estimable" row.
        groups: {block: columns} whose columns are reported as levels of the block.

    Returns:
        A DataFrame: term, variable, level, the term_estimate columns, n and, for a logit,
        n_set_aside.
    """
    if terms is None:
        # exog_names: the design's columns, without an ordinal logit's cut points
        terms = [t for t in fit.model.exog_names if t != "const"]
        terms += [r["term"] for r in set_aside if r["reported"]]
    rows = []
    for term in terms:
        variable, level = _variable_and_level(term, groups or {})
        rows.append(
            {
                "term": term,
                "variable": variable,
                "level": level,
                **term_estimate(fit, term, set_aside),
                "n": int(fit.nobs),
            }
        )
    table = pd.DataFrame(rows)
    if _is_logit(fit):
        table["n_set_aside"] = sum(r["n"] for r in set_aside)
    return table


def fit_summary(fit):
    """A fit's size and goodness of fit.

    Args:
        fit: A fit from stats.fit_model.

    Returns:
        A dict: n and k (regressors, the constant left out), then r2 and adj_r2 for an
        OLS, or pseudo_r2 (McFadden) and llf for a maximum-likelihood fit.
    """
    row = {"n": int(fit.nobs), "k": int(fit.df_model)}
    if isinstance(fit.model, sm.OLS):
        return {**row, "r2": float(fit.rsquared), "adj_r2": float(fit.rsquared_adj)}
    return {**row, "pseudo_r2": float(fit.prsquared), "llf": float(fit.llf)}


def model_tables(fits, extra=None):
    """Several fits as two tables, one model per column of a regression table.

    Args:
        fits: {model name: a fit from stats.fit_model}, in the table's column order.
        extra: {model name: {column: value}} added to that model's fit row (e.g. the
            Shapley-Owen shares of R^2; a model without one is left blank).

    Returns:
        (coefficients, fit): every model's coefficient_table rows, with model first; and
        one fit_summary row per model, with model first and the extra columns.
    """
    coefficients = pd.concat(
        [coefficient_table(fit).assign(model=name) for name, fit in fits.items()],
        ignore_index=True,
    )
    coefficients = coefficients[["model", *coefficients.columns.drop("model")]]
    fit = pd.DataFrame(
        [
            {"model": name, **fit_summary(f), **(extra or {}).get(name, {})}
            for name, f in fits.items()
        ]
    )
    return coefficients, fit


def prefixed(row, prefix, keys=None):
    """A row's keys prefixed, for a table with several models or tests per row.

    Args:
        row: A dict of results.
        prefix: The model's or test's name, e.g. "m1".
        keys: The keys to keep, in order (default: all of them); ESTIMATE_KEYS keeps a
            term_estimate's estimate, SE, CI and p.

    Returns:
        {prefix_key: value}.
    """
    return {f"{prefix}_{key}": row[key] for key in (keys or row)}


def estimate_text(row, name="aOR", signed=False):
    """An estimate and its CI as text.

    Args:
        row: A dict with estimate, ci_lo and ci_hi (term_estimate).
        name: The estimate's name in the text.
        signed: Write the numbers with their sign (for a difference).

    Returns:
        "aOR = 1.23 [0.98, 1.54]" (or "diff = +0.12 [-0.01, +0.25]"), or "not estimable".
    """
    if np.isnan(row["estimate"]):
        return "not estimable"
    f = "+.2f" if signed else ".2f"
    return f"{name} = {row['estimate']:{f}} [{row['ci_lo']:{f}}, {row['ci_hi']:{f}}]"


# ---------------------------------------------------------------- shares and counts
def share_row(k, n):
    """A share with its 95% Wilson interval, in percent.

    Args:
        k: The respondents with the trait.
        n: The respondents in the base.

    Returns:
        A dict: k, n, share_pct, lo_pct and hi_pct.
    """
    lo, hi = wilson(k, n)
    return {
        "k": int(k),
        "n": int(n),
        "share_pct": 100 * k / n,
        "lo_pct": 100 * float(lo),
        "hi_pct": 100 * float(hi),
    }


def crosstab(a, b, levels=(0, 1), column_levels=None):
    """The table of counts of two answers.

    Args:
        a: The rows' answers.
        b: The columns' answers.
        levels: The rows' levels, in order, each kept (0 for a level with no
            respondents); None keeps the levels observed. Default: a 0/1 answer.
        column_levels: The columns' levels, likewise (default: levels).

    Returns:
        A DataFrame of counts, rows a's levels and columns b's.
    """
    table = pd.crosstab(a, b)
    column_levels = levels if column_levels is None else column_levels
    if levels is not None:
        table = table.reindex(index=list(levels), fill_value=0)
    if column_levels is not None:
        table = table.reindex(columns=list(column_levels), fill_value=0)
    return table


# ---------------------------------------------------------------- numbers quoted in the text
def numbers_table(rows):
    """The numbers the text quotes that are not a cell of a results CSV, as one table.

    Each run_* script with such numbers builds them in its quoted_numbers section and writes
    this table to outputs/results/<section>/numbers_<script>.csv (build_samples.py writes its
    own to data/processed/<version>/numbers_build_samples.csv); aibenefits/report/latex_macros/
    formats them as LaTeX macros.

    Args:
        rows: (name, value, description) triples: a snake_case name with its unit as a
            suffix (_pct on 0-100, _n, _pp, _sd, _coef, _ci_lo, _ci_hi, _p, _q, ...), the raw
            unrounded value, and what the number is.

    Returns:
        A DataFrame with columns name, value and description, one row per number.

    Raises:
        ValueError: If a name is repeated.
    """
    table = pd.DataFrame(rows, columns=["name", "value", "description"])
    repeated = table.name[table.name.duplicated()].tolist()
    if repeated:
        raise ValueError(f"numbers named twice: {', '.join(repeated)}")
    return table
