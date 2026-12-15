"""Model fitting and statistical tests used by more than one section.

Standard errors follow one rule in every analysis (one row per respondent, unweighted, so
no clustering or survey design):
  - OLS: HC3 robust standard errors, with t(n - k) p-values and confidence intervals
    (OLS_COV).
  - Maximum-likelihood models (logit, ordinal logit, multinomial logit, and average
    marginal effects from them): the robust (Huber-White sandwich) covariance, with
    normal p-values and intervals (MLE_COV). statsmodels computes this sandwich, HC0, for
    these models whatever HC label is passed, so it is labeled HC0 here.
  - Joint tests: Wald chi-square on the model's robust covariance (wald_joint, joint_tests).
  - Confidence intervals come from the fit (conf_int), never from a hard-coded 1.96.

Every model is fitted by fit_model on a design matrix from design(): the regressors are
listed as columns, a categorical variable as its dummies (recode.dummies, named
variable=level, so blocks_of groups each variable's columns), and the constant is "const".

Missing values follow one rule in every model (the coding side is in utils/recode.py):
  - Complete cases: design() keeps the rows with the outcome and every regressor present.
    There is no imputation: item nonresponse is under 1% of respondents on any regressor
    (nov_2026), too little for complete cases to bias the estimates.
  - Models that are compared (nested specifications, successive controls, R^2 gains) are
    fitted on the complete cases of the largest of them, so they share their rows
    (fit_nested).
  - The n reported with a model is the rows in its fit (fit.nobs), never the sample's size.

Separation in binary logits follows one rule too (fit_logit):
  - A 0/1 term whose respondents all have the outcome, or none do, has no finite
    maximum-likelihood estimate (quasi-complete separation). Its respondents and its
    dummy are set aside, repeatedly until no term is separated, as Stata's -logit- does
    ("predicts failure perfectly; N obs not used"). In the limit those respondents add
    nothing to the likelihood or the robust SEs, so the other estimates are the MLE of
    the full model. A term that the analysis reports is then "not estimable: k of n
    reported"; a set-aside control level is listed in a note (utils/results.py). A
    separated reference level stops the run (no contrast of that covariate is estimable):
    merge levels or change the reference.
  - Separation by a combination of terms, which no single term shows, is detected by
    linear programming (Konis 2007) and stops the run.
  - Every maximum-likelihood fit must converge to finite estimates and SEs, with no
    coefficient beyond MAX_ABS_COEF (check_mle); there is no silencing of convergence
    warnings and no carrying on with a failed fit.
  - n is the number of rows in the fit; joint tests are over the estimable terms, with
    their df.
  - Sparse contrasts are flagged, not suppressed: min_cell is the smallest cell of a 0/1
    term's 2 x 2 (the term's level vs its reference, by outcome), and an estimate with
    min_cell < MIN_CELL is flagged sparse.

Tests on tables of counts (contingency_test) default to one rule: Fisher's exact test for a
2 x 2, else the chi-square test, or the Fisher-Freeman-Halton exact test by Monte Carlo if
an expected count is below 5. A section that uses another test says so where it calls it
(method="chi2" or "fisher").
"""

import math
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import linprog
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests

# The covariance options of every statsmodels fit (see the module docstring)
OLS_COV = dict(cov_type="HC3", use_t=True)
MLE_COV = dict(cov_type="HC0")

# Separation and convergence (see the module docstring)
MIN_CELL = (
    5  # a contrast with fewer events or non-events in either group is flagged sparse
)
MAX_ABS_COEF = 15  # exp(15) is an odds ratio above 3 million: a coefficient running off to infinity
LOGIT_FIT = dict(method="newton", maxiter=200, disp=0, **MLE_COV)
ORDINAL_FIT = dict(method="bfgs", disp=False, maxiter=500, **MLE_COV)
MNLOGIT_FIT = dict(method="newton", maxiter=500, disp=0, **MLE_COV)

Z_95 = stats.norm.ppf(0.975)  # the normal quantile of a 95% interval (wilson)


# ---------------------------------------------------------------- design matrices
def _outcome(y, index):
    """An outcome as a float Series.

    Args:
        y: The outcome, one value per row (a Series, array or list).
        index: The row labels to give it.

    Returns:
        A float Series on index, keeping y's name if it has one.
    """
    return pd.Series(
        np.asarray(y, dtype=float), index=index, name=getattr(y, "name", None)
    )


def design(y, data, columns, constant=True):
    """The outcome and design matrix of a model.

    Args:
        y: The outcome, one value per row of data.
        data: A DataFrame holding the regressors.
        columns: Regressor columns of data (a categorical variable as its dummies).
        constant: Add the constant, "const", as the first column.

    Returns:
        (y, X) as floats, on the rows with no missing value, without the columns that are
        constant in those rows (a level with no respondents).
    """
    X = data[columns].astype(float)
    y = _outcome(y, data.index)
    rows = y.notna() & X.notna().all(axis=1)
    y, X = y[rows], X[rows]
    X = X.loc[:, X.nunique() > 1]
    return y, sm.add_constant(X, has_constant="add") if constant else X


def blocks_of(names):
    """Group design columns by the variable they belong to.

    Args:
        names: Design column names.

    Returns:
        {variable: its columns}: a dummy variable=level belongs to its variable, any other
        column to itself; the constant is left out.
    """
    blocks = {}
    for name in names:
        if name != "const":
            blocks.setdefault(variable_of(name), []).append(name)
    return blocks


def variable_of(term):
    """The variable a design column belongs to.

    Args:
        term: A design column, e.g. "gender=Other" or "hispanic".

    Returns:
        The part before "=" ("gender"), or the term itself if it has no "=".
    """
    return term.split("=")[0]


def level_name(term):
    """A design column written as variable=level.

    Args:
        term: A design column, e.g. "gender=Other" or "hispanic".

    Returns:
        The term as it is if it holds "=", else term=1 ("hispanic" -> "hispanic=1").
    """
    return term if "=" in term else f"{term}=1"


def _at_reference(X, columns):
    """The rows at a variable's reference level: every one of its 0/1 columns is 0.

    Args:
        X: The design matrix (a DataFrame).
        columns: The variable's columns (blocks_of); for a single 0/1 column, that column.

    Returns:
        A boolean array, one value per row of X.
    """
    return (X[columns] == 0).all(axis=1).to_numpy()


# ---------------------------------------------------------------- fitting
def fit_model(kind, y, X, report=None, label=None):
    """Fit a regression of y on the design matrix X, with the shared standard errors.

    Args:
        kind: "ols" (HC3, t), "logit" (robust SEs, the separation rule: fit_logit),
            "ordinal" (proportional-odds logit, robust SEs; X without the constant) or
            "mnlogit" (multinomial logit of integer categories, robust SEs).
        y: The outcome, from design().
        X: The design matrix, from design().
        report: For a logit, the terms whose estimates the analysis reports (fit_logit).
        label: Names the model in errors (default: the kind and the outcome's name).

    Returns:
        (fit, set_aside): the statsmodels fit, and the levels set aside for separation
        (fit_logit records; [] for every kind but the logit).

    Raises:
        ValueError: If kind is not one of the four.
        RuntimeError: If a maximum-likelihood fit fails check_mle (or fit_logit's checks).
    """
    label = label or f"{kind} of {getattr(y, 'name', None) or 'the outcome'}"
    if kind == "ols":
        return sm.OLS(y, X).fit(**OLS_COV), []
    if kind == "logit":
        return fit_logit(y, X, report=report, label=label)
    if kind == "ordinal":
        return check_mle(
            OrderedModel(y, X, distr="logit").fit(**ORDINAL_FIT), label
        ), []
    if kind == "mnlogit":
        return check_mle(sm.MNLogit(y.astype(int), X).fit(**MNLOGIT_FIT), label), []
    raise ValueError(f"unknown model kind: {kind}")


def fit_nested(kind, y, data, specifications, report=None):
    """Fit nested specifications on the complete cases of the largest one.

    Args:
        kind: The model kind (fit_model).
        y: The outcome, one value per row of data.
        data: A DataFrame holding the regressors.
        specifications: {name: regressor columns}, each nested in the next, the largest
            last.
        report: For logits, the terms the analysis reports (fit_logit).

    Returns:
        {name: (fit, set_aside)}, in the order of specifications.
    """
    y = _outcome(y, data.index)
    rows = design(y, data, list(specifications.values())[-1])[0].index
    return {
        name: fit_model(
            kind, *design(y.loc[rows], data.loc[rows], columns), report=report
        )
        for name, columns in specifications.items()
    }


def r_squared(y, data, columns):
    """The R^2 of the OLS of y on data[columns] (design), 0 without regressors.

    Args:
        y: The outcome, one value per row of data.
        data: A DataFrame holding the regressors.
        columns: Regressor columns of data.

    Returns:
        The R^2, a float.
    """
    if not columns:
        return 0.0
    return sm.OLS(*design(y, data, columns)).fit().rsquared


def _is_binary(x):
    """Whether every value is 0 or 1.

    Args:
        x: A Series or array.

    Returns:
        A bool.
    """
    return bool(np.isin(np.asarray(x, dtype=float), (0.0, 1.0)).all())


def separated_levels(y, X):
    """The 0/1 terms, and the reference levels, in which the outcome is constant.

    A level whose respondents all have the outcome, or none do, has no finite
    maximum-likelihood coefficient: the fit pushes it towards -/+ infinity.

    Args:
        y: The 0/1 outcome, one value per row of X.
        X: The design matrix (a DataFrame). Constant columns (the intercept) and columns
            that are not 0/1 are skipped. A variable's reference level is the rows where
            all of its columns (blocks_of) are 0 (for a single 0/1 column, where it is 0).

    Returns:
        One dict per separated level: term (the design column, or the covariate for a
        reference level), n (respondents at the level), n_events and reference.
    """
    y = np.asarray(y, dtype=float)
    hits = []

    def check(term, rows, reference):
        """Record the level if its outcome is constant.

        Args:
            term: The level's design column, or its covariate for a reference level.
            rows: A boolean array of the level's rows.
            reference: Whether the level is a reference level.
        """
        n = int(rows.sum())
        n_events = int(y[rows].sum())
        if n and n_events in (0, n):
            hits.append(dict(term=term, n=n, n_events=n_events, reference=reference))

    for col in X.columns:
        x = X[col].to_numpy(dtype=float)
        if _is_binary(x) and not (x == 1).all():
            check(col, x == 1, False)
    for block, cols in blocks_of(X.columns).items():
        if all(_is_binary(X[c]) for c in cols):
            check(block, _at_reference(X, cols), True)
    return hits


def separation_direction(y, X, tol=1e-6):
    """A direction in which the outcome is (quasi-completely) separated, or None.

    Linear programming check of Konis (2007): the MLE exists unless some b != 0 has
    (2y - 1) * Xb >= 0 for every row. It finds separation by a combination of
    columns, which no single column shows.

    Args:
        y: The 0/1 outcome, one value per row of X.
        X: The design matrix (a DataFrame).
        tol: The smallest objective counted as a separating direction.

    Returns:
        b as a Series over X's columns (scaled to max |b| = 1), or None if there is none.

    Raises:
        RuntimeError: If the linear program fails.
    """
    A = (2 * np.asarray(y, dtype=float) - 1)[:, None] * X.to_numpy(dtype=float)
    res = linprog(
        -A.sum(axis=0),
        A_ub=-A,
        b_ub=np.zeros(len(A)),
        bounds=[(-1, 1)] * A.shape[1],
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(f"separation check failed: {res.message}")
    return pd.Series(res.x, index=X.columns) if -res.fun > tol else None


def check_mle(fit, label):
    """Raise unless a maximum-likelihood fit converged to finite estimates and SEs.

    statsmodels only warns when the optimizer stops at maxiter, and the caller carries on
    with whatever it had: a separated coefficient can come back as "converged" at -100. So
    every coefficient must also be within MAX_ABS_COEF.

    Args:
        fit: A fitted statsmodels maximum-likelihood results object.
        label: Names the model in errors.

    Returns:
        The fit.

    Raises:
        RuntimeError: If the fit did not converge, has a non-finite estimate or SE, or a
            coefficient beyond MAX_ABS_COEF.
    """
    params = np.asarray(fit.params, dtype=float).ravel()
    se = np.asarray(fit.bse, dtype=float).ravel()
    if not fit.mle_retvals.get("converged", False):
        raise RuntimeError(f"{label}: the model did not converge")
    if not (np.isfinite(params).all() and np.isfinite(se).all()):
        raise RuntimeError(f"{label}: non-finite estimates or standard errors")
    if np.abs(params).max() > MAX_ABS_COEF:
        raise RuntimeError(
            f"{label}: a coefficient of {params[np.abs(params).argmax()]:+.1f} "
            "(an outcome probably separated by a covariate)"
        )
    return fit


def fit_logit(y, X, report=None, label="logit"):
    """Logistic regression with robust (sandwich) SEs, separated levels set aside.

    Each 0/1 term in which the outcome is constant (separated_levels) has its rows and
    its column set aside, repeatedly until none is left; columns emptied by that are
    dropped too. Then the outcome must not be separated by any combination of terms
    (separation_direction), and the fit must pass check_mle. Called through fit_model.

    Args:
        y: The 0/1 outcome, one value per row of X (no missing values).
        X: The design matrix, a DataFrame with the constant (no missing values).
        report: The terms whose estimates the analysis reports (None: every term). Only
            used to mark each set-aside level as reported or not.
        label: Names the model in errors.

    Returns:
        (fit, set_aside): the statsmodels fit, and one dict per set-aside level (see
        separated_levels) with "reported" added.

    Raises:
        ValueError: If y or X has a missing value.
        RuntimeError: If a reference level is separated, if a combination of terms
            separates the outcome, or if the fit fails check_mle.
    """
    y = _outcome(y, X.index)
    X = X.astype(float)
    if y.isna().any() or X.isna().any().any():
        raise ValueError(f"{label}: missing values; pass complete cases")
    constant = [c for c in X.columns if (X[c] == 1).all()]
    set_aside = []
    while hits := separated_levels(y, X):
        if reference := [h for h in hits if h["reference"]]:
            h = reference[0]
            raise RuntimeError(
                f"{label}: the reference level of {h['term']} separates the outcome "
                f"({h['n_events']} of {h['n']} reported); merge levels or change the reference"
            )
        hit = hits[0]
        set_aside.append({**hit, "reported": report is None or hit["term"] in report})
        rows = X[hit["term"]] == 1
        X, y = X[~rows].drop(columns=hit["term"]), y[~rows]
        X = X[[c for c in X.columns if c in constant or X[c].nunique() > 1]]
    if (direction := separation_direction(y, X)) is not None:
        terms = list(direction.index[direction.abs() > 1e-6])
        raise RuntimeError(
            f"{label}: the outcome is separated by a combination of {terms}"
        )
    fit = sm.Logit(y, X).fit(**LOGIT_FIT)
    return check_mle(fit, label), set_aside


def min_cell(fit, term):
    """The smallest cell of a 0/1 term's 2 x 2 in the fit's rows.

    The 2 x 2 is the term's level vs its reference level (the rows where every column of
    its variable, blocks_of, is 0), by outcome.

    Args:
        fit: A logit fit from fit_model.
        term: A design column of the fit.

    Returns:
        The smallest cell count, or NaN if the term is not 0/1.
    """
    X = pd.DataFrame(fit.model.exog, columns=fit.model.exog_names)
    y = np.asarray(fit.model.endog, dtype=float)
    if not _is_binary(X[term]):
        return np.nan
    level = X[term].to_numpy() == 1
    reference = _at_reference(X, blocks_of(X.columns)[variable_of(term)])
    return int(
        min(
            y[level].sum(),
            (1 - y[level]).sum(),
            y[reference].sum(),
            (1 - y[reference]).sum(),
        )
    )


# ---------------------------------------------------------------- tests on a fit
def wald_linear(fit, restrictions):
    """Chi-squared Wald test of R b = 0 on a fit's robust covariance.

    Args:
        fit: A fitted statsmodels results object.
        restrictions: One {parameter name: weight} dict per row of R.

    Returns:
        (statistic, degrees of freedom, p).
    """
    R = np.zeros((len(restrictions), len(fit.params)))
    for row, weights in enumerate(restrictions):
        for name, weight in weights.items():
            R[row, fit.params.index.get_loc(name)] = weight
    statistic = float(fit.wald_test(R, scalar=True, use_f=False).statistic)
    return (
        statistic,
        len(restrictions),
        float(stats.chi2.sf(statistic, len(restrictions))),
    )


def wald_joint(fit, terms):
    """Chi-squared Wald test that all the listed coefficients of a fit are zero.

    Args:
        fit: A fitted statsmodels results object.
        terms: Parameter names; names not in the model are skipped.

    Returns:
        (statistic, degrees of freedom, p); (NaN, 0, NaN) if no term is in the model.
    """
    terms = [t for t in terms if t in fit.params.index]
    if not terms:
        return np.nan, 0, np.nan
    return wald_linear(fit, [{term: 1.0} for term in terms])


def joint_tests(fit, variables):
    """One joint Wald test per variable: the test that all its coefficients are zero.

    A categorical variable is tested over its levels; a binary or continuous one has a
    single coefficient, whose joint test equals its own Wald test.

    Args:
        fit: A fitted statsmodels results object.
        variables: {variable: parameter names}; names not in the fit are skipped, so a
            variable with none left gets NaN.

    Returns:
        A DataFrame with one row per variable: variable, statistic, df, p and n.
    """
    rows = []
    for variable, terms in variables.items():
        statistic, df, p = wald_joint(fit, terms)
        rows.append(
            {
                "variable": variable,
                "statistic": statistic,
                "df": df,
                "p": p,
                "n": int(fit.nobs),
            }
        )
    return pd.DataFrame(rows, columns=["variable", "statistic", "df", "p", "n"])


# ---------------------------------------------------------------- tests on counts
def contingency_test(table, method="auto", seed=20260813):
    """P-value of the test of independence in an r x c table of counts.

    Args:
        table: 2-D array of counts.
        method: "auto" (the shared rule: empty rows and columns are dropped, then Fisher's
            exact test for a 2 x 2, else the chi-square test without continuity correction,
            or the Fisher-Freeman-Halton exact test by Monte Carlo if an expected count is
            below 5); "chi2" (scipy's chi-square test on the table as given, with Yates'
            correction for a 2 x 2); "fisher" (Fisher's exact test on the 2 x 2 as given).
        seed: Random seed for the Monte Carlo test.

    Returns:
        The p-value; with "auto", NaN if fewer than two non-empty rows or columns remain.

    Raises:
        ValueError: If method is not one of the three.
    """
    table = np.asarray(table)
    if method == "chi2":
        return stats.chi2_contingency(table)[1]
    if method == "fisher":
        return stats.fisher_exact(table)[1]
    if method != "auto":
        raise ValueError(f"unknown contingency test: {method}")
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if min(table.shape) < 2:
        return np.nan
    if table.shape == (2, 2):
        return stats.fisher_exact(table)[1]
    if (stats.contingency.expected_freq(table) >= 5).all():
        return stats.chi2_contingency(table, correction=False)[1]
    monte_carlo = stats.MonteCarloMethod(
        n_resamples=200_000, rng=np.random.default_rng(seed)
    )
    return stats.fisher_exact(table, method=monte_carlo).pvalue


def rank_test(*groups):
    """P-value of a rank test that the groups come from one distribution.

    Args:
        *groups: The values of each group (no missing values): two groups get the
            two-sided Mann-Whitney U test, more get the Kruskal-Wallis test.

    Returns:
        The p-value.
    """
    if len(groups) == 2:
        return stats.mannwhitneyu(*groups, alternative="two-sided")[1]
    return stats.kruskal(*groups)[1]


def group_comparison(a, b, labels=("a", "b"), test="fisher"):
    """Compare one answer between two groups.

    Args:
        a: The answers of the first group (NaN: blank or invalid, left out).
        b: The answers of the second group (likewise).
        labels: Names of the two groups, the prefixes of the result's keys.
        test: "fisher" (a 0/1 answer: each group's share in percent, Fisher's exact test)
            or "rank" (a count or score: each group's mean, the Mann-Whitney U test).

    Returns:
        A dict: <label>_pct (or <label>_mean) and <label>_n for each group, n_missing (the
        blank or invalid answers in both groups) and p.
    """
    n_missing = int(pd.Series(a).isna().sum() + pd.Series(b).isna().sum())
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    if test == "fisher":
        table = [
            [int(a.sum()), int(len(a) - a.sum())],
            [int(b.sum()), int(len(b) - b.sum())],
        ]
        values, p = (
            ("pct", a.mean() * 100, b.mean() * 100),
            contingency_test(table, method="fisher"),
        )
    else:
        values, p = ("mean", a.mean(), b.mean()), rank_test(a, b)
    unit, value_a, value_b = values
    return {
        f"{labels[0]}_{unit}": value_a,
        f"{labels[1]}_{unit}": value_b,
        f"{labels[0]}_n": len(a),
        f"{labels[1]}_n": len(b),
        "n_missing": n_missing,
        "p": p,
    }


# ---------------------------------------------------------------- multiple testing
def bh(p_values):
    """Benjamini-Hochberg adjusted p-values (q-values), in the order given.

    Args:
        p_values: P-values; NaN entries (tests not run) are left out of the correction.

    Returns:
        A float array of q-values, NaN where the p-value was NaN.
    """
    p = np.asarray(p_values, dtype=float)
    q = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


def add_q(table, p="p", by=None, name="q"):
    """Add BH q-values to a table of tests, over all of it or within families.

    Args:
        table: One row per test.
        p: The column of p-values (NaN: a test not run, left out).
        by: Column (or list of columns) defining the families; None for one family.
        name: The column of q-values to add.

    Returns:
        A copy of table with the q-value column.
    """
    if by is None:
        q = bh(table[p])
    else:
        q = table.groupby(by, sort=False, dropna=False)[p].transform(bh).astype(float)
    return table.assign(**{name: q})


# ---------------------------------------------------------------- other statistics
def standardize(x):
    """Mean 0, SD 1, where SD is the sample SD (ddof=1), as everywhere in the analyses.

    Args:
        x: A Series or array.

    Returns:
        (x - mean) / SD, of the same type as x.
    """
    return (x - x.mean()) / x.std(ddof=1)


def wilson(k, n, z=Z_95):
    """Wilson score interval for a proportion (95% by default).

    Args:
        k: Successes (a number or an array).
        n: Trials, of the same shape as k.
        z: The normal quantile of the interval's confidence level.

    Returns:
        (lo, hi) as proportions, floats or float arrays of k's shape.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return center - half, center + half


def shapley_owen(blocks, r_squared):
    """Split a regression's R^2 across blocks of regressors (Shapley-Owen).

    Each block gets its gain in R^2 when it is added, averaged over every order in which
    the blocks could enter. The shares add up to the full R^2.

    Args:
        blocks: {block name: list of regressors}, in a fixed order.
        r_squared: A function from a list of regressors to the R^2 of the model with
            them (0 for an empty list). It is called once per distinct ordered list of
            regressors: the blocks already in, in the order they are listed, then the
            block being added. A set of blocks reached in different orders is fitted once
            per order (the R^2 is the same up to rounding).

    Returns:
        {block name: share of R^2}.
    """
    names = list(blocks)
    k = len(names)
    cache = {}

    def fit(regressors):
        """The R^2 with these regressors, each ordered list fitted once.

        Args:
            regressors: A list of regressors.

        Returns:
            The R^2 (0 for an empty list).
        """
        key = tuple(regressors)
        if key not in cache:
            cache[key] = r_squared(list(regressors)) if regressors else 0.0
        return cache[key]

    shares = {}
    for block in names:
        others = [b for b in names if b != block]
        total = 0.0
        for size in range(k):
            weight = (
                math.factorial(size) * math.factorial(k - size - 1) / math.factorial(k)
            )
            for subset in combinations(others, size):
                without = [regressor for b in subset for regressor in blocks[b]]
                total += weight * (fit(without + blocks[block]) - fit(without))
        shares[block] = total
    return shares
