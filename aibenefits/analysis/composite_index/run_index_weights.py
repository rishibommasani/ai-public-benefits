"""Robustness checks on the benefits index, on the November 2026 Prolific sample.

    Effects reweighted   positive and negative effects among US chatbot users: shares in our
                         sample, shares reweighted to US chatbot users (usage frequency and
                         age), and the implied number of US adults
    Weights triangle     robustness of the main results to every weighting of the index's
                         three parts
    Main specification   the main specification (column 3 of the main-specification table)
                         under five weightings of the index
    Leave one item out   the Spearman correlation between the index and the index without
                         each of its 29 items

Inputs, in data/processed/nov_2026/, built by aibenefits/sample/build_samples.py; answers as
text, no identifier used:
    --descriptive-sample  core_sample.csv: the 1,853 current chatbot users.
    --sample              regression_sample.csv: the regression sample (1,707).

Samples. The two descriptive checks use the core sample, setting aside only invalid answers
(aibenefits/sample/quality_checks.py, the shared rule of utils/recode.py): effects
reweighted uses the respondents with valid positive- and negative-effects answers, leave
one item out those whose index is defined (valid effects answers and at least one category
rated). The models (main specification and weights triangle) use the regression sample:
the core sample less respondents who fail a quality check (1,719) or miss a covariate (1,707).

The index. Three parts, each on a 0-1 scale:
    P = share of the 8 positive effects ticked
    U = mean usefulness (0-4, divided by 4) over the categories used
    N = share of the 11 negative effects ticked
    Benefits index = 1/2 (P + U) - N

Effects reweighted. Weights are raked (iterative proportional fitting) to two margins of US
chatbot users: usage frequency (Gottfried et al. 2026, Pew ATP W187, asked of chatbot users,
n = 2,605: several times a day or more 33%, about once a day 16%, several times a week 20%,
once a week or less 31%) and age (Pew's share using chatbots by age, 66/61/42/23% at
18-29/30-49/50-64/65+, applied to ACS 2024 adults by five-year age group). US adults:
reweighted share times the 133 million US adults (49% of 271.5 million, as in adoption_benefits)
who used AI chatbots.

Main specification. The main specification (OLS, HC3 standard errors, index standardized)
with five indexes as the outcome:
    (1) Baseline             1/2 (P + U) - N
    (2) Equal z-scores       [z(P) + z(U) - z(N)] / 3                (Kling, Liebman and Katz 2007)
    (3) Inverse covariance   z-scores weighted by the row sums of the inverse of their
                             correlation matrix                       (Anderson 2008)
    (4) Equal thirds         (P + U - N) / 3
    (5) LifeVal weights      1/2 (P + U^LV) - N, where U^LV weights each category's
                             usefulness by the willingness to pay for AI help in that
                             activity in LifeVal (Yang et al. 2026, Table 1), rescaled to
                             the standard deviation of U
with a Shapley-Owen decomposition of R^2 over four blocks of covariates.

Weights triangle. Any standardized index built from the three parts is
a z(P) + b z(U) - c z(N) with a + b + c = 1: a point on a triangle. The main specification
is re-estimated at every point of a 1% grid, and each panel shows where a coefficient keeps
the baseline's sign and 5% significance.

Leave one item out. Without a positive (negative) effect, P (N) is the share of the other
7 (10) effects. Without a category, U is the mean usefulness over the respondent's other
categories, and respondents who use only that category are left out of that comparison.

Outputs (under --out-dir, default outputs/, in results/composite_index/)
    results/effects_reweighted.csv                      effects reweighted (tab_effects_reweighted)
    results/index_weights_triangle_grid.csv             weights triangle: every weighting and whether
                                                        each result holds
    results/index_weights_triangle_points.csv           the reference indexes on the triangle
    results/index_weights_triangle_panels.csv           each panel's regressor: baseline and LifeVal
                                                        estimates, share of weightings where it holds
    results/index_weights_main_specification_coefficients.csv
    results/index_weights_main_specification_fit.csv    main specification, five indexes: coefficients,
                                                        and N, R^2 and Shapley shares
                                                        (tab_index_weights_main_specification)
    results/index_weights_correlations.csv              correlations between the five indexes
                                                        (tab_index_correlations)
    results/index_weights_leave_one_item_out.csv        the 29 Spearman correlations
    results/numbers_index_weights.csv                   numbers quoted in the text: the range of the
                                                        correlations and of the triangle's holds shares

aibenefits/report/latex_tables/composite_index.py writes the tables (latex_tables/tab_*.tex) from
the results CSVs, and aibenefits/report/figures/composite_index.py draws the weights triangle
from the triangle CSVs. Raking and the weights grid are in models.py.

Run, from the repo root:
    uv run python -m aibenefits.analysis.composite_index.run_index_weights [--descriptive-sample PATH] [--sample PATH] [--out-dir FOLDER]
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aibenefits.analysis.composite_index.data import (
    EFFECT_LABELS,
    INDEX_NAMES,
    SHAPLEY_GROUPS,
    index_elements,
    recode,
)
from aibenefits.analysis.composite_index.external_data import (
    FREQUENCY_TARGET,
    age_target,
    lifeval_weights,
)
from aibenefits.analysis.composite_index.models import holds, rake, weight_sweep
from aibenefits.analysis.utils.population import US_USERS_M
from aibenefits.analysis.utils.recode import (
    BENEFIT_INDICATORS,
    DOMAIN_KEYS,
    DOMAIN_LABELS,
    HARM_INDICATORS,
    MAIN_SPECIFICATION,
)
from aibenefits.analysis.utils.results import model_tables, numbers_table
from aibenefits.analysis.utils.stats import (
    design,
    fit_model,
    r_squared,
    shapley_owen,
    standardize,
)
from aibenefits.config import OUTPUTS, PROCESSED
from aibenefits.sample.codebook import CODEBOOK

# Our usage frequency and age options -> the bins of the targets (FREQUENCY_TARGET, age_target)
FREQUENCY_BIN = {
    1: "Several times a day or more",
    2: "About once a day",
    3: "Several times a week",
    4: "Once a week or less",
    5: "Once a week or less",
    6: "Once a week or less",
}
AGE_BIN = {
    1: "18--24",
    2: "25--34",
    3: "35--44",
    4: "45--54",
    5: "55--64",
    6: "65+",
    7: "65+",
    8: "65+",
}
# The regressors shown in the weights triangle, one panel each: (regressor, label)
TRIANGLE_PANELS = [
    ("age=55+", "Age 55+"),
    ("gender=Male", "Male"),
    ("education=Bachelor's", "Bachelor's"),
    ("race=Black", "Black"),
    ("hispanic", "Hispanic / Latino"),
    ("chatbot=Claude", "Claude"),
    ("frequency=Multiple times a day", "Multiple times a day"),
    ("paid", "Paid subscriber / access"),
]
GRID_STEP = 0.01


# ---------------------------------------------------------------- the index
def usefulness_parts(df):
    """Each domain's usefulness on a 0-1 scale, and the number of domains rated.

    A domain not used or not rated is 0 here and is not counted in the number rated, so a sum
    of the parts over the number rated is the mean over the rated domains, as in
    sample/build_samples.py.

    Args:
        df: A recoded sample.

    Returns:
        (parts, n_rated): a DataFrame with one column per domain key, and the number of
        domains rated (NaN if none is).
    """
    useful = pd.DataFrame({key: df[f"useful_{key}"] for key in DOMAIN_KEYS.values()})
    return (useful / 4).fillna(0.0), useful.notna().sum(axis=1).where(lambda n: n > 0)


def index_parts(df):
    """The index's elements and its three parts, as the checks use them.

    Args:
        df: A recoded sample.

    Returns:
        (effects, usefulness, n_rated, b1, b2, h): index_elements(df), usefulness_parts(df),
        and the positive-effects, usefulness and harms parts.
    """
    effects = index_elements(df)
    usefulness, n_rated = usefulness_parts(df)
    # U as the mean of the 0-1 usefulness, summed in this order: the leave-one-item-out
    # Spearman correlations are sensitive to ties in the index
    return (
        effects,
        usefulness,
        n_rated,
        effects["b1"],
        usefulness.sum(axis=1) / n_rated,
        effects["h"],
    )


def build_indexes(b1, b2, h, b2_lifeval):
    """The five indexes of the main-specification table.

    Args:
        b1: The positive-effects part.
        b2: The usefulness part.
        h: The harms part.
        b2_lifeval: Usefulness weighted by the LifeVal willingness to pay.

    Returns:
        (indexes, anderson): a DataFrame with one column per INDEX_NAMES index, and the
        inverse-covariance weights on (z(P), z(U), -z(N)).
    """
    indexes = pd.DataFrame(index=b1.index)
    indexes["baseline"] = 0.5 * (b1 + b2) - h
    indexes["equal_z"] = (standardize(b1) + standardize(b2) - standardize(h)) / 3
    # Anderson (2008): standardize, flip harms, weight by row sums of the inverse correlation matrix.
    parts = pd.DataFrame(
        {"b1": standardize(b1), "b2": standardize(b2), "minus_h": -standardize(h)}
    )
    anderson = np.linalg.inv(parts.corr().to_numpy()).sum(axis=1)
    anderson = anderson / anderson.sum()
    indexes["inverse_covariance"] = parts.to_numpy() @ anderson
    indexes["equal_thirds"] = (b1 + b2 - h) / 3
    indexes["lifeval"] = (
        0.5 * (b1 + b2_lifeval * b2.std(ddof=1) / b2_lifeval.std(ddof=1)) - h
    )
    return indexes[list(INDEX_NAMES)], anderson


def index_regressions(df, indexes):
    """The main specification with each index, standardized, as the outcome.

    Args:
        df: The recoded regression sample.
        indexes: build_indexes()'s indexes.

    Returns:
        ({index: fit}, {index: {block: Shapley-Owen share of R^2}}).

    Raises:
        AssertionError: If an index's Shapley shares do not add up to its R^2.
    """
    fits, shapley = {}, {}
    for name in INDEX_NAMES:
        outcome = standardize(indexes[name])
        y, X = design(outcome, df, MAIN_SPECIFICATION)
        fits[name], _ = fit_model("ols", y, X)
        shapley[name] = shapley_owen(SHAPLEY_GROUPS, partial(r_squared, outcome, df))
        assert np.isclose(sum(shapley[name].values()), fits[name].rsquared), (
            "Shapley shares do not add up"
        )
    return fits, shapley


# ---------------------------------------------------------------- effects reweighted
def reweighted_row(group, item, x, w, users):
    """One row of the effects-reweighted table.

    Args:
        group: The table's group (positive, negative).
        item: The row's item.
        x: Each respondent's 0/1 value.
        w: The raking weights.
        users: US chatbot users (millions).

    Returns:
        A dict: group, item, unweighted and reweighted (%), and us_adults_millions.
    """
    x = np.asarray(x, float)
    share, weighted = 100 * x.mean(), 100 * np.average(x, weights=w)
    return {
        "group": group,
        "item": item,
        "unweighted": share,
        "reweighted": weighted,
        "us_adults_millions": weighted * users / 100,
    }


def effects_reweighted(df, effects):
    """Shares of each effect, unweighted and raked to US chatbot users, and the implied US adults.

    Args:
        df: The recoded core sample, valid effects answers.
        effects: index_elements(df).

    Returns:
        (table, w): table has one row per row of tab_effects_reweighted: group (positive,
        negative, frequency, age), item (an effect column, any_positive / any_negative /
        no_negative, or a margin level), unweighted, reweighted (%) and us_adults_millions;
        for a weighting margin, unweighted is our sample's share and reweighted the target
        share. Effects are sorted by their share in our sample. w is the raking weights.
    """
    frequency = df["USE_FREQUENCY"].map(
        {CODEBOOK["USE_FREQUENCY"][o]: b for o, b in FREQUENCY_BIN.items()}
    )
    age = df["AGE"].map({CODEBOOK["AGE"][o]: b for o, b in AGE_BIN.items()})
    frequency_target = pd.Series(FREQUENCY_TARGET, dtype=float)
    ages = age_target()
    w = rake([frequency, age], [frequency_target, ages])
    row = partial(reweighted_row, w=w, users=US_USERS_M)
    any_positive = effects[BENEFIT_INDICATORS].sum(axis=1) > 0
    any_negative = effects[HARM_INDICATORS].sum(axis=1) > 0
    rows = [
        *(
            row("positive", c, effects[c])
            for c in sorted(BENEFIT_INDICATORS, key=lambda c: -effects[c].mean())
        ),
        row("positive", "any_positive", any_positive),
        *(
            row("negative", c, effects[c])
            for c in sorted(HARM_INDICATORS, key=lambda c: -effects[c].mean())
        ),
        row("negative", "any_negative", any_negative),
        row("negative", "no_negative", ~any_negative),
    ]
    for group, margin, target in [
        ("frequency", frequency, frequency_target),
        ("age", age, ages),
    ]:
        for level, t in target.items():
            rows.append(
                {
                    "group": group,
                    "item": level,
                    "unweighted": 100 * (margin == level).mean(),
                    "reweighted": t,
                    "us_adults_millions": t * US_USERS_M / 100,
                }
            )
    return pd.DataFrame(rows), w


# ---------------------------------------------------------------- weights triangle
def effective_weights(raw_weights, b1, b2, h):
    """The shares of the standardized parts implied by weights on the 0-1 parts.

    Args:
        raw_weights: Weights on (P, U, N).
        b1: The positive-effects part.
        b2: The usefulness part.
        h: The harms part.

    Returns:
        The weights on (z(P), z(U), -z(N)), summing to 1.
    """
    effective = np.asarray(raw_weights, float) * np.array(
        [b1.std(ddof=1), b2.std(ddof=1), h.std(ddof=1)]
    )
    return effective / effective.sum()


def weights_triangle(df, b1, b2, h, indexes, anderson, fits):
    """The numbers the weights triangle plots: the main specification at every weighting.

    Args:
        df: The recoded regression sample.
        b1: The positive-effects part.
        b2: The usefulness part.
        h: The harms part.
        indexes: build_indexes()'s indexes.
        anderson: build_indexes()'s inverse-covariance weights.
        fits: index_regressions()'s fits.

    Returns:
        grid: one row per weighting, its weights on z(P), z(U), -z(N) and, for each panel
            regressor, 1 (baseline sign, p < 0.05), 0 (not significant) or -1 (opposite
            sign, p < 0.05).
        points: the reference indexes and their weights on z(P), z(U), -z(N).
        panels: one row per panel regressor: the baseline and LifeVal estimates and p,
            LifeVal's status, and the shares of weightings where the baseline result holds
            or is reversed (%).

    Raises:
        AssertionError: If the baseline index is not at its point of the triangle.
    """
    baseline_weights = effective_weights([0.5, 0.5, 1.0], b1, b2, h)
    points = [
        ("Benefits index (paper)", baseline_weights),
        ("Equal z-scores", np.full(3, 1 / 3)),
        ("Inverse covariance", anderson),
        ("Equal thirds", effective_weights([1.0, 1.0, 1.0], b1, b2, h)),
    ]
    on_triangle = (
        np.column_stack([standardize(b1), standardize(b2), -standardize(h)])
        @ baseline_weights
    )
    assert np.isclose(np.corrcoef(on_triangle, indexes["baseline"])[0, 1], 1), (
        "baseline is not at its point"
    )
    focal = [name for name, _ in TRIANGLE_PANELS]
    base, lifeval = fits["baseline"], fits["lifeval"]
    baseline_sign = np.sign([base.params[name] for name in focal])
    grid, coef, tstat, critical = weight_sweep(
        b1, b2, h, df[MAIN_SPECIFICATION], MAIN_SPECIFICATION, focal, GRID_STEP
    )
    status = holds(coef, tstat, critical, baseline_sign)
    lifeval_holds = [
        0
        if lifeval.pvalues[name] >= 0.05
        else (1 if np.sign(lifeval.params[name]) == sign else -1)
        for name, sign in zip(focal, baseline_sign)
    ]
    grid_table = pd.DataFrame(grid, columns=["w_b1", "w_b2", "w_minus_h"])
    grid_table[focal] = status
    points_table = pd.DataFrame(
        [
            {"index": name, "w_b1": w[0], "w_b2": w[1], "w_minus_h": w[2]}
            for name, w in points
        ]
    )
    panels = pd.DataFrame(
        [
            {
                "regressor": name,
                "label": label,
                "baseline_estimate": base.params[name],
                "baseline_p": base.pvalues[name],
                "lifeval_estimate": lifeval.params[name],
                "lifeval_p": lifeval.pvalues[name],
                "lifeval_holds": lifeval_holds[p],
                "holds_share": 100 * np.mean(status[:, p] == 1),
                "reversed_share": 100 * np.mean(status[:, p] == -1),
            }
            for p, (name, label) in enumerate(TRIANGLE_PANELS)
        ]
    )
    return grid_table, points_table, panels


# ---------------------------------------------------------------- leave one item out
def leave_one_item_out(df, effects, usefulness, n_rated, b1, b2, h):
    """The Spearman correlation between the index and the index without each of its 29 items.

    Args:
        df: The recoded core sample, index defined.
        effects: index_elements(df).
        usefulness: usefulness_parts()'s parts.
        n_rated: usefulness_parts()'s number of domains rated.
        b1: The positive-effects part.
        b2: The usefulness part.
        h: The harms part.

    Returns:
        A DataFrame: kind, item, n (respondents with both indexes) and spearman.
    """
    index = 0.5 * (b1 + b2) - h
    without = []
    for column in BENEFIT_INDICATORS:
        b1_without = (8 * b1 - effects[column]) / 7
        without.append(
            ("Positive effect", EFFECT_LABELS[column], 0.5 * (b1_without + b2) - h)
        )
    for column in HARM_INDICATORS:
        h_without = (11 * h - effects[column]) / 10
        without.append(
            ("Negative effect", EFFECT_LABELS[column], 0.5 * (b1 + b2) - h_without)
        )
    for key, label in DOMAIN_LABELS.items():
        others = n_rated - df[f"useful_{key}"].notna()
        b2_without = ((usefulness.sum(axis=1) - usefulness[key]) / others).where(
            others > 0
        )
        without.append(("Usefulness", label, 0.5 * (b1 + b2_without) - h))
    rows = []
    for kind, label, alternative in without:
        defined = alternative.notna()
        rows.append(
            {
                "kind": kind,
                "item": label,
                "n": int(defined.sum()),
                "spearman": stats.spearmanr(index[defined], alternative[defined])[0],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/composite_index/numbers_index_weights.csv;
# aibenefits/report/latex_macros/composite_index.py formats them as LaTeX macros. Nothing else in
# this file reads them.
def quoted_numbers(items, panels):
    """The numbers the text quotes that are not a cell of a results CSV.

    Args:
        items: leave_one_item_out().
        panels: weights_triangle()'s panels.

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    # --- Leave one item out
    rows.append(
        (
            "leave_one_out_min",
            items["spearman"].min(),
            f"lowest Spearman correlation, index vs index without one of its {len(items)} items",
        )
    )
    rows.append(("leave_one_out_max", items["spearman"].max(), "highest"))
    # --- Weights triangle: the regressors significant at the baseline weights
    significant = panels[panels["baseline_p"] < 0.05]
    rows.append(
        (
            "holds_min_pct",
            significant["holds_share"].min(),
            "share of weightings where a regressor significant at the baseline holds: lowest panel (%)",
        )
    )
    rows.append(
        ("holds_max_pct", significant["holds_share"].max(), "highest panel (%)")
    )
    return numbers_table(rows)


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    """Parse the command line.

    Args:
        argv: The arguments (default: sys.argv).

    Returns:
        The options: descriptive_sample, sample and out_dir.
    """
    p = argparse.ArgumentParser(description="Robustness checks on the benefits index.")
    p.add_argument(
        "--descriptive-sample",
        type=Path,
        default=PROCESSED / "core_sample.csv",
        help="sample of the effects reweighted and leave one item out (default: %(default)s)",
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=PROCESSED / "regression_sample.csv",
        help="regression sample to read (default: %(default)s)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS,
        help="outputs folder; results/composite_index/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Run the robustness checks and write results/ under --out-dir.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "composite_index"
    core = recode(
        pd.read_csv(
            args.descriptive_sample, low_memory=False, float_precision="round_trip"
        )
    )
    df = recode(
        pd.read_csv(args.sample, low_memory=False, float_precision="round_trip")
    )
    print(f"Respondents: {len(core):,} (core), {len(df):,} (regression)")

    # The descriptive checks, on the core sample: valid effects answers, and index defined
    core_effects = index_elements(core)
    valid = core[core_effects["b1"].notna() & core_effects["h"].notna()]
    reweighted, w = effects_reweighted(valid, index_elements(valid))
    defined = core[core_effects["cbi"].notna()]
    items = leave_one_item_out(defined, *index_parts(defined))

    # The models, on the regression sample
    _, usefulness, n_rated, b1, b2, h = index_parts(df)
    b2_lifeval = (
        usefulness.to_numpy()
        @ lifeval_weights()[usefulness.columns].to_numpy()
        / n_rated
    )
    indexes, anderson = build_indexes(b1, b2, h, b2_lifeval)
    fits, shapley = index_regressions(df, indexes)
    grid, points, panels = weights_triangle(df, b1, b2, h, indexes, anderson, fits)

    results.mkdir(parents=True, exist_ok=True)
    reweighted.to_csv(results / "effects_reweighted.csv", index=False)
    indexes.corr().rename_axis("index").reset_index().to_csv(
        results / "index_weights_correlations.csv", index=False
    )
    items.to_csv(results / "index_weights_leave_one_item_out.csv", index=False)
    coefficients, fit = model_tables(fits, shapley)
    coefficients.to_csv(
        results / "index_weights_main_specification_coefficients.csv", index=False
    )
    fit.to_csv(results / "index_weights_main_specification_fit.csv", index=False)
    grid.to_csv(results / "index_weights_triangle_grid.csv", index=False)
    points.to_csv(results / "index_weights_triangle_points.csv", index=False)
    panels.to_csv(results / "index_weights_triangle_panels.csv", index=False)
    quoted_numbers(items, panels).to_csv(
        results / "numbers_index_weights.csv", index=False
    )

    print(
        f"Effects reweighted: raked to usage frequency and age; Kish effective n {w.sum() ** 2 / (w**2).sum():.0f}, "
        f"largest weight {w.max():.2f}; US chatbot users {US_USERS_M:.1f} million"
    )
    print(
        f"\nLeave one item out: Spearman {items['spearman'].min():.3f} to {items['spearman'].max():.3f}"
    )
    print(
        "\nInverse-covariance weights on z(P), z(U), -z(N): "
        + ", ".join(f"{x:.3f}" for x in anderson)
    )
    print("Correlations between the indexes:")
    print(indexes.rename(columns=INDEX_NAMES).corr().round(3).to_string())
    print(
        "R^2: "
        + ", ".join(
            f"{INDEX_NAMES[name]} {fits[name].rsquared:.3f}" for name in INDEX_NAMES
        )
    )
    print(f"\nWeights triangle: {len(grid):,} weightings on a {GRID_STEP:.0%} grid")
    for _, row in panels.iterrows():
        print(
            f"  {row['label']:26s} holds on {row['holds_share']:5.1f}%, "
            f"reversed on {row['reversed_share']:4.1f}%   "
            f"baseline {row['baseline_estimate']:+.3f} (p = {row['baseline_p']:.3f})   "
            f"LifeVal {row['lifeval_estimate']:+.3f} (p = {row['lifeval_p']:.3f})"
        )


if __name__ == "__main__":
    main()
