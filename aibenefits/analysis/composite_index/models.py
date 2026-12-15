"""Estimation specific to the composite index analyses (no I/O).

  - raking (iterative proportional fitting) to target margins
  - the weights grid: the main specification for every weighting of the index's three parts
  - GDP-B weight recovery: the GDP-B logit, the index weights that best match its valuation,
    their fit in and out of sample, and logit average marginal effects. These replicate
    GDP-B's own estimator (a Newton-Raphson logit), not the shared fits of utils/stats.py.

The specifications (which regressors each model uses) are in the run_* files.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import lsq_linear

from aibenefits.analysis.utils.stats import standardize


# ---------------------------------------------------------------- raking
def rake(groups, targets, iterations=200):
    """Iterative proportional fitting: weights whose shares match each target margin.

    Args:
        groups: One Series per margin: each respondent's level.
        targets: One Series per margin: each level's target share (%).
        iterations: The number of passes over the margins.

    Returns:
        The weights, an array with mean 1.

    Raises:
        AssertionError: If the weighted shares do not match the targets.
    """
    w = np.ones(len(groups[0]))
    for _ in range(iterations):
        for g, t in zip(groups, targets):
            share = pd.Series(w).groupby(g.to_numpy()).sum() / w.sum() * 100
            w = w * g.map(t / share).to_numpy()
    for g, t in zip(groups, targets):
        share = pd.Series(w).groupby(g.to_numpy()).sum() / w.sum() * 100
        assert np.allclose(share[t.index], t, atol=1e-6), "raking did not converge"
    return w / w.mean()


# ---------------------------------------------------------------- weights grid
#
# OLS is linear in the outcome, so the coefficients and residuals of the three standardized
# parts give the regression of any weighted index directly; HC3 standard errors use the same
# leverage for every index.


def weight_sweep(b1, b2, h, data, regressors, focal, step):
    """The main specification for every weighting a z(P) + b z(U) - c z(N), a + b + c = 1.

    Args:
        b1: The positive-effects part, P.
        b2: The usefulness part, U.
        h: The negative-effects part, N.
        data: The regressors.
        regressors: The regressor columns, in order.
        focal: The regressors whose coefficients are returned.
        step: The grid step.

    Returns:
        (grid, coef, tstat, critical): one row of weights per weighting; each focal
        regressor's coefficient and HC3 t-statistic (one column each); the 5% critical value.
    """
    Z = np.column_stack([standardize(b1), standardize(b2), -standardize(h)])
    X = np.column_stack(
        [np.ones(len(data))] + [data[name].to_numpy(float) for name in regressors]
    )
    n, k = X.shape
    A = np.linalg.solve(X.T @ X, X.T)  # OLS operator (k x n)
    leverage = np.sum(X * A.T, axis=1)
    coefficients = A @ Z
    residuals = Z - X @ coefficients
    steps = int(round(1 / step))
    grid = (
        np.array(
            [
                (i, j, steps - i - j)
                for i in range(steps + 1)
                for j in range(steps + 1 - i)
            ]
        )
        / steps
    )
    rows = [1 + regressors.index(name) for name in focal]
    coef = np.empty((len(grid), len(rows)))
    tstat = np.empty_like(coef)
    for g, w in enumerate(grid):
        scale = (Z @ w).std(ddof=1)
        scaled_residuals = (residuals @ w) / (1 - leverage)
        se = np.sqrt((A[rows] ** 2) @ scaled_residuals**2) / scale
        coef[g] = coefficients[rows] @ w / scale
        tstat[g] = coef[g] / se
    return grid, coef, tstat, stats.t.ppf(0.975, n - k)


def holds(coef, tstat, critical, baseline_sign):
    """Whether each result keeps the baseline's sign and 5% significance.

    Args:
        coef: Coefficients (weightings x regressors).
        tstat: Their t-statistics.
        critical: The 5% critical value.
        baseline_sign: Each regressor's sign under the baseline index.

    Returns:
        An array of coef's shape: 1 (baseline sign, p < 0.05), -1 (opposite sign,
        p < 0.05) or 0 (not significant).
    """
    significant = np.abs(tstat) >= critical
    return np.where(~significant, 0, np.where(np.sign(coef) == baseline_sign, 1, -1))


# ---------------------------------------------------------------- GDP-B weight recovery
def logit(X, y, ridge=1e-8):
    """Logit by Newton-Raphson (a tiny ridge keeps it stable in cross-validation folds).

    Args:
        X: The design matrix, with the constant.
        y: The 0/1 outcome.
        ridge: Added to the Hessian's diagonal.

    Returns:
        (beta, converged). converged: the Newton step fell below 1e-10 within 100
        iterations, with no linear predictor at the +/-30 clip. Under separation a
        coefficient runs off towards infinity (held back only by the ridge), so the fit
        does not converge (utils/stats.py, separation rule).
    """
    beta = np.zeros(X.shape[1])
    converged = False
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        hessian = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.lstsq(hessian, X.T @ (y - p), rcond=None)[0]
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            converged = True
            break
    return beta, converged and bool(np.abs(X @ beta).max() < 30)


def predicted_valuation(X, ln_price, keep):
    """Step 1: v = X gamma, the GDP-B logit index without the intercept and the price term.

    Args:
        X: The covariates, with the constant.
        ln_price: The log price offered.
        keep: 1 if the respondent kept access (declined the offer).

    Returns:
        (gamma, whether the logit converged).
    """
    beta, converged = logit(np.column_stack([X, ln_price]), keep)
    return beta[1:-1], converged


def weights_from(F, v, baseline):
    """Step 3: v on (1, predicted elements), with and without the sign constraints.

    Args:
        F: The predicted index elements (respondents x elements).
        v: The predicted valuation.
        baseline: The benefits index's weights; their signs constrain the constrained LS.

    Returns:
        {method: weights} for "CBI" (the baseline), "Constrained LS" and "Unconstrained LS".
    """
    Z = np.column_stack([np.ones(len(F)), F])
    lower = [-np.inf] + [0.0 if b > 0 else -np.inf for b in baseline]
    upper = [np.inf] + [np.inf if b > 0 else 0.0 for b in baseline]
    return {
        "CBI": baseline,
        "Constrained LS": lsq_linear(Z, v, bounds=(lower, upper)).x[1:],
        "Unconstrained LS": np.linalg.lstsq(Z, v, rcond=None)[0][1:],
    }


def correlation(a, b):
    """The Pearson correlation of two arrays.

    Args:
        a: An array.
        b: An array of the same length.

    Returns:
        The correlation; NaN if either is constant.
    """
    return (
        np.corrcoef(a, b)[0, 1]
        if np.std(a, ddof=1) > 0 and np.std(b, ddof=1) > 0
        else np.nan
    )


def recover_weights(d, terms, elements, baseline):
    """Steps 1-3 on the matched sample, with the weights rescaled to the index's SD.

    Args:
        d: The matched sample (ln_price, keep, the covariates and the index elements).
        terms: The GDP-B covariates.
        elements: The index elements.
        baseline: The benefits index's weights on the elements.

    Returns:
        ({method: weights}, {method: in-sample correlation of the predicted index with v}).

    Raises:
        RuntimeError: If the GDP-B logit does not converge.
    """
    X = np.column_stack([np.ones(len(d)), d[terms].to_numpy(float)])
    C = d[elements].to_numpy(float)
    gamma, converged = predicted_valuation(
        X, d["ln_price"].to_numpy(float), d["keep"].to_numpy(float)
    )
    if not converged:
        raise RuntimeError(
            "GDP-B logit on the matched sample did not converge (separation?)"
        )
    v = X[:, 1:] @ gamma
    F = X @ np.linalg.lstsq(X, C, rcond=None)[0]  # step 2
    weights = weights_from(F, v, baseline)
    weights = {
        m: w * (C @ baseline).std(ddof=1) / (C @ w).std(ddof=1)
        for m, w in weights.items()
    }
    return weights, {m: correlation(F @ w, v) for m, w in weights.items()}


def out_of_sample_fit(d, terms, elements, baseline, folds, repeats, seed):
    """Steps 1-3 on all folds but one, scored on the held-out fold, averaged over repeats.

    Args:
        d: The matched sample.
        terms: The GDP-B covariates.
        elements: The index elements.
        baseline: The benefits index's weights on the elements.
        folds: The number of cross-validation folds.
        repeats: The number of random splits.
        seed: The random seed.

    Returns:
        ({method: mean correlation}, the number of training sets whose GDP-B logit did not
        converge: near separation, held finite only by the ridge; see the race=other robustness check).
    """
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(len(d)), d[terms].to_numpy(float)])
    C = d[elements].to_numpy(float)
    ln_price, keep = d["ln_price"].to_numpy(float), d["keep"].to_numpy(float)
    fits = {m: [] for m in ["CBI", "Constrained LS", "Unconstrained LS"]}
    not_converged = 0
    for _ in range(repeats):
        v_out = np.empty(len(d))
        predicted = {m: np.empty(len(d)) for m in fits}
        for test in np.array_split(rng.permutation(len(d)), folds):
            train = np.setdiff1d(np.arange(len(d)), test)
            gamma, converged = predicted_valuation(
                X[train], ln_price[train], keep[train]
            )
            not_converged += not converged
            delta = np.linalg.lstsq(X[train], C[train], rcond=None)[0]
            v_out[test] = X[test][:, 1:] @ gamma
            for m, w in weights_from(
                X[train] @ delta, X[train][:, 1:] @ gamma, baseline
            ).items():
                predicted[m][test] = X[test] @ delta @ w
        for m in fits:
            fits[m].append(correlation(predicted[m], v_out))
    return {m: float(np.mean(f)) for m, f in fits.items()}, not_converged


def logit_ame(y, X):
    """Logit average marginal effects with robust (delta-method) standard errors, as in GDP-B.

    A replication of GDP-B's own estimates, so it keeps their estimator (Newton-Raphson logit,
    HC0 sandwich by hand) rather than the shared statsmodels options of utils/stats.py.

    Args:
        y: The 0/1 outcome.
        X: The design matrix, with the constant.

    Returns:
        (beta, ame, p): the coefficients, the average marginal effects and their p-values.

    Raises:
        RuntimeError: If the logit does not converge.
    """
    n, k = X.shape
    beta, converged = logit(X, y, ridge=0.0)
    if not converged:
        raise RuntimeError(
            "GDP-B logit (marginal effects) did not converge (separation?)"
        )
    p = 1 / (1 + np.exp(-X @ beta))
    w = p * (1 - p)
    bread = np.linalg.inv((X * w[:, None]).T @ X)
    scores = X * (y - p)[:, None]
    cov = bread @ scores.T @ scores @ bread
    ame = w.mean() * beta
    jacobian = w.mean() * np.eye(k) + np.outer(beta, (w * (1 - 2 * p)) @ X / n)
    se = np.sqrt(np.diag(jacobian @ cov @ jacobian.T))
    return beta, ame, 2 * stats.norm.sf(np.abs(ame / se))
