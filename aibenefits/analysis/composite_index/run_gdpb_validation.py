"""GDP-B and the benefits index: validation of the index weights against GDP-B, November 2026.

    Weights table      index weights that best match the GDP-B valuation (3 components, 29 items)
    Regression table   the main specification on all respondents with those weights
    Numbers            the numbers of the text on GDP-B that no results CSV holds

Inputs (GDP-B reading needs openpyxl)
    regression_sample.csv     November 2026 regression sample (1,707 respondents, answers
                              as text; data/processed/nov_2026/, built by
                              aibenefits/sample/build_samples.py)
    nov_2026/public_crosswalk.csv
                              PLACEHOLDER: PROLIFIC_PID for each respondent_id of the November
                              2026 public file, to merge with GDP-B on the Prolific ID. Private
                              (held by the team only) and not in the repository. Pass it with --crosswalk PATH (or set
                              CROSSWALK_FILE below). Never commit it.
    GDP-B answers             PLACEHOLDER: the GDP-B data are proprietary and are not in the
                              repository. Pass your local copy with --gdpb PATH (or set
                              GDPB_FILE below). Never commit it. Only aggregate results are
                              written. Expected: the GDP-B team's November 2026 export
                              (crossover_nov2026_wta_demographics_usage.xlsx), sheet "data",
                              one row per respondent, with the columns PROLIFIC_PID, sample,
                              wta_offer, wta_accept, age, female, college, income, nonurban,
                              race_cat (and black, asian, hispanic, other, multiracial),
                              usagefreq_h, nprod, workuse, paidsub, writing, guidance,
                              technical, multimedia, seeking, selfexp.

Sample. The GDP-B November 2026 wave (fielded on Prolific 15-26 November 2026, just before our
survey), as exported by the GDP-B team: the 1,168 respondents of our core sample who are in
GDP-B's cleaned November samples (908 new, 260 recontacted), already screened by GDP-B.
Merged on the Prolific ID with the regression sample (the core sample after the checks of
aibenefits/sample/quality_checks.py, 1,707), keeping respondents who answer every covariate
of GDP-B Table 4, column 3: N = 1,068 (832 new, 236 recontacted). Usage frequency is the
GDP-B team's harmonization of the four November levels to GDP-B's three-point scale
(external_data.gdpb_november).

Weights, for 3 components (P, U, N) and for the 29 items
    1. GDP-B logit of keeping access (declining the offer) on ln(price) and the covariates X;
       predicted valuation v_i = X_i' gamma (the randomized price term left out).
    2. OLS of each index element on (1, X); predicted elements.
    3. Regress v_i on (1, predicted elements). The coefficients are the weights:
         constrained LS    benefits >= 0, negative effects <= 0
         unconstrained LS  any sign (minimum-norm solution: with 29 items it is not identified)
       Rescaled so the reweighted index has the standard deviation of the benefits index.
    Fit: correlation of the predicted index with v, in sample and out of sample (10-fold
    cross-validation, 20 repeats, steps 1-3 on the training folds).

Regression table. The constrained LS weights applied to all 1,707 respondents; main
specification (column 3), OLS of the standardized index, HC3 standard errors, Shapley-Owen
decomposition of R^2.

Outputs (under --out-dir, default outputs/, in results/composite_index/)
    results/gdpb_weights.csv               weights table: the weights, and their fit in and out of
    results/gdpb_weights_fit.csv           sample (tab_gdpb_weights)
    results/gdpb_regression_coefficients.csv
    results/gdpb_regression_fit.csv        regression table: coefficients, and N, R^2 and Shapley
                                           shares (tab_gdpb_regression)
    results/numbers_gdpb_validation.csv    numbers quoted in the text (the quoted_numbers section)

aibenefits/report/latex_tables/composite_index.py writes the tables (latex_tables/tab_*.tex) from
the results CSVs.
The GDP-B weight recovery is in models.py.

Run, from the repo root:
    uv run python -m aibenefits.analysis.composite_index.run_gdpb_validation --gdpb PATH/TO/crossover_nov2026_wta_demographics_usage.xlsx --crosswalk PATH/TO/nov_2026/public_crosswalk.csv [--sample PATH] [--out-dir FOLDER]
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from aibenefits.analysis.composite_index.data import (
    B2_PARTS,
    ITEM_LABELS,
    SHAPLEY_GROUPS,
    index_elements,
    recode,
)
from aibenefits.analysis.composite_index.external_data import (
    GDPB_SHEET,
    TASKS,
    gdpb_november,
    with_prolific_pid,
)
from aibenefits.analysis.composite_index.models import (
    logit_ame,
    out_of_sample_fit,
    recover_weights,
)
from aibenefits.analysis.utils.recode import (
    BENEFIT_INDICATORS,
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

# ---------------------------------------------------------------------------
# PLACEHOLDERS for the private inputs, which are not in this repository. Replace these
# paths with your local copies, or pass --gdpb PATH and --crosswalk PATH. Never commit
# either file.
#   GDP-B export: proprietary; the GDP-B team's November 2026 export, sheet "data". The
#     columns it needs are listed in the docstring.
#   Crosswalk: respondent_id -> PROLIFIC_PID for the November 2026 public file
#     (data/public/nov_2026/survey_responses_public.csv); held by the team only.
GDPB_FILE = Path("PATH/TO/crossover_nov2026_wta_demographics_usage.xlsx")
CROSSWALK_FILE = Path("PATH/TO/nov_2026/public_crosswalk.csv")
# ---------------------------------------------------------------------------
FOLDS, REPEATS, SEED = 10, 20, 42
# Levels of aggregation: element (index_elements column) -> benefits index weight. The
# constrained LS keeps the signs.
INDEX_ELEMENT_WEIGHTS = {
    "3 components": {"b1": 0.5, "b2": 0.5, "h": -1.0},
    "29 items": {
        **{k: 1 / 16 for k in BENEFIT_INDICATORS},
        **{k: 0.5 for k in B2_PARTS},
        **{k: -1 / 11 for k in HARM_INDICATORS},
    },
}
# GDP-B Table 4, column 3 covariates
COVARIATES = [
    "age",
    "female",
    "college",
    "income",
    "nonurban",
    "race=black",
    "race=asian",
    "race=hispanic",
    "race=other",
    "race=multi",
    "usage_freq",
    "n_products",
    "work_use",
    "paid_sub",
    *TASKS,
]
METHODS = ["CBI", "Constrained LS", "Unconstrained LS"]


# ---------------------------------------------------------------- the samples
def cbi_items(df):
    """One row per respondent: Prolific ID, the index, and every element of the index.

    Args:
        df: The recoded regression sample, with PROLIFIC_PID.

    Returns:
        pid, index_elements(df), and our survey's age and gender (to describe the matched
        sample).

    Raises:
        AssertionError: If a level's weights do not give the index.
    """
    d = index_elements(df)
    d.insert(0, "pid", df["PROLIFIC_PID"].astype(str).str.strip())
    d["our_age_55_plus"] = df["age"].eq("55+").astype(float)
    d["our_male"] = df["gender"].eq("Male").astype(float)
    for weights in INDEX_ELEMENT_WEIGHTS.values():
        assert np.allclose(
            d[list(weights)].to_numpy() @ np.array(list(weights.values())), d["cbi"]
        )
    return d


def usable(df, terms, min_count=3):
    """The covariates that vary enough to enter the GDP-B logit.

    Args:
        df: The matched sample.
        terms: Covariate columns.
        min_count: The fewest respondents an indicator needs on either side.

    Returns:
        The terms that are not constant and, for an indicator, have min_count respondents
        on either side.
    """
    keep = []
    for t in terms:
        x = df[t]
        binary = set(x.unique()) <= {0.0, 1.0}
        if x.nunique() >= 2 and not (
            binary and min(x.sum(), len(x) - x.sum()) < min_count
        ):
            keep.append(t)
    return keep


def matched_sample(cbi, gdpb):
    """The respondents in both surveys who answer every covariate.

    The GDP-B export is already screened by GDP-B (external_data.gdpb_november).

    Args:
        cbi: cbi_items() of the regression sample.
        gdpb: The GDP-B November wave (external_data.gdpb_november).

    Returns:
        (d, terms, n_both): the matched sample, with keep (1 if the respondent kept access);
        the usable covariates; and the respondents in both surveys before those missing a
        covariate are dropped.
    """
    d = cbi.merge(gdpb, on="pid", how="inner", validate="one_to_one")
    n_both = len(d)
    d = d.dropna(subset=["ln_price"] + COVARIATES).reset_index(drop=True)
    d["keep"] = 1 - d["accept"]
    return d, usable(d, COVARIATES), n_both


# ---------------------------------------------------------------- weights
def all_weights(d, terms):
    """The weights and their fit in and out of sample, for both levels of aggregation.

    Args:
        d: The matched sample.
        terms: The GDP-B covariates.

    Returns:
        {level: {"elements", "weights", "fit" (in sample), "cv" (out of sample),
        "cv_not_converged"}}.

    Raises:
        AssertionError: If a level's weights do not give the index.
    """
    results = {}
    for level, index_weights in INDEX_ELEMENT_WEIGHTS.items():
        elements = list(index_weights)
        baseline = np.array(list(index_weights.values()))
        assert np.allclose(d[elements].to_numpy(float) @ baseline, d["cbi"]), (
            "index weights do not give the index"
        )
        weights, fit = recover_weights(d, terms, elements, baseline)
        cv, not_converged = out_of_sample_fit(
            d, terms, elements, baseline, FOLDS, REPEATS, SEED
        )
        results[level] = {
            "elements": elements,
            "weights": weights,
            "fit": fit,
            "cv": cv,
            "cv_not_converged": not_converged,
        }
    return results


def weights_results(results, n):
    """The weights table's numbers (tab_gdpb_weights).

    Args:
        results: all_weights().
        n: The matched sample's size.

    Returns:
        weights: one row per level and element: level, element and each method's weight.
        fit: one row per level and measure (in sample, out of sample): the correlation of each
            method's fitted values with GDP-B, and n.
    """
    weights, fit = [], []
    for level, r in results.items():
        for k, element in enumerate(r["elements"]):
            weights.append(
                {
                    "level": level,
                    "element": element,
                    **{m: r["weights"][m][k] for m in METHODS},
                }
            )
        for measure, values in [("in sample", r["fit"]), ("out of sample", r["cv"])]:
            fit.append(
                {
                    "level": level,
                    "measure": measure,
                    **{m: values[m] for m in METHODS},
                    "n": n,
                }
            )
    return pd.DataFrame(weights), pd.DataFrame(fit)


def robustness_weights(d, terms):
    """all_weights() without the other-race indicator, on the same respondents.

    The few respondents of other race make the GDP-B logit close to separation in some
    cross-validation folds; dropping the indicator pools them with White.

    Args:
        d: The matched sample.
        terms: The GDP-B covariates.

    Returns:
        all_weights() without race=other, with n_dropped (the respondents of other race).
    """
    robustness = all_weights(d, [t for t in terms if t != "race=other"])
    robustness["n_dropped"] = int(d["race=other"].sum())
    return robustness


def gdpb_logit(d, terms):
    """The GDP-B logit of keeping access on the matched sample, with average marginal effects.

    Args:
        d: The matched sample.
        terms: The GDP-B covariates.

    Returns:
        (beta, ame, p) of models.logit_ame, on (const, terms, ln_price).
    """
    X = np.column_stack(
        [np.ones(len(d)), d[terms].to_numpy(float), d["ln_price"].to_numpy(float)]
    )
    return logit_ame(d["keep"].to_numpy(float), X)


# ---------------------------------------------------------------- main specification
def constrained_indexes(cbi, results):
    """The index and the constrained LS indexes on all respondents.

    Args:
        cbi: cbi_items() of the regression sample.
        results: all_weights().

    Returns:
        {"CBI": the index, level: the index with that level's constrained LS weights}.
    """
    indexes = {"CBI": cbi["cbi"].to_numpy(float)}
    for level in INDEX_ELEMENT_WEIGHTS:
        r = results[level]
        indexes[level] = (
            cbi[r["elements"]].to_numpy(float) @ r["weights"]["Constrained LS"]
        )
    return indexes


def full_sample_regressions(df, indexes):
    """The main specification (column 3) with each index, standardized, as the outcome.

    Args:
        df: The recoded regression sample.
        indexes: constrained_indexes().

    Returns:
        ({index: fit}, {index: {block: Shapley-Owen share of R^2}}).

    Raises:
        AssertionError: If an index's Shapley shares do not add up to its R^2.
    """
    fits, shapley = {}, {}
    for name, index in indexes.items():
        outcome = standardize(pd.Series(index))
        y, X = design(outcome, df, MAIN_SPECIFICATION)
        fits[name], _ = fit_model("ols", y, X)
        shapley[name] = shapley_owen(SHAPLEY_GROUPS, partial(r_squared, outcome, df))
        assert np.isclose(sum(shapley[name].values()), fits[name].rsquared), (
            "Shapley shares do not add up"
        )
    return fits, shapley


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/composite_index/numbers_gdpb_validation.csv;
# aibenefits/report/latex_macros/composite_index.py formats them as LaTeX macros (the weights, their
# fit and the regression R^2 it reads from the results CSVs). Nothing else in this file reads them.
def quoted_numbers(
    n_regression,
    export,
    n_both,
    d,
    terms,
    cbi,
    results,
    robustness,
    indexes,
    regressions,
    shapley,
    logit_fit,
):
    """The numbers the text quotes that are not a cell of a results CSV.

    Args:
        n_regression: The regression sample's size.
        export: The GDP-B November export (gdpb_november).
        n_both: The regression-sample respondents also in the GDP-B export, before those
            missing a covariate are dropped.
        d: The matched sample.
        terms: The GDP-B covariates.
        cbi: cbi_items() of the regression sample.
        results: all_weights().
        robustness: robustness_weights().
        indexes: constrained_indexes().
        regressions: full_sample_regressions()'s fits.
        shapley: full_sample_regressions()'s Shapley shares.
        logit_fit: gdpb_logit().

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    items = results["29 items"]
    constrained_items = dict(zip(items["elements"], items["weights"]["Constrained LS"]))
    kept = [k for k, w in constrained_items.items() if abs(w) >= 0.0005]
    beta, ame, p = logit_fit
    gdpb = {
        name: (ame[j], p[j]) for j, name in enumerate(["const"] + terms + ["ln_price"])
    }

    # --- Sample (relationship with GDP-B)
    rows.append(("regression_n", n_regression, "respondents in our regression sample"))
    rows.append(
        (
            "gdpb_export_n",
            len(export),
            "core-sample respondents in GDP-B's cleaned November 2026 samples",
        )
    )
    rows.append(
        (
            "gdpb_export_new_n",
            int(export["sample"].eq("new").sum()),
            "of which new GDP-B respondents",
        )
    )
    rows.append(
        (
            "gdpb_export_recontact_n",
            int(export["sample"].eq("recontact").sum()),
            "of which recontacted GDP-B respondents",
        )
    )
    rows.append(
        (
            "in_both_n",
            n_both,
            "regression-sample respondents also in the GDP-B November export",
        )
    )
    rows.append(
        (
            "matched_n",
            len(d),
            "matched sample: in the regression sample, every covariate",
        )
    )
    rows.append(
        (
            "matched_share_pct",
            100 * len(d) / n_regression,
            "matched sample as a share of the regression sample (%)",
        )
    )
    rows.append(
        (
            "matched_new_n",
            int(d["sample"].eq("new").sum()),
            "matched sample: new GDP-B respondents",
        )
    )
    rows.append(
        (
            "matched_recontact_n",
            int(d["sample"].eq("recontact").sum()),
            "matched sample: recontacted GDP-B respondents",
        )
    )
    rows.append(("covariates_n", len(terms), "GDP-B Table 4 (col. 3) covariates used"))
    rows.append(
        ("keep_access_pct", 100 * d["keep"].mean(), "matched sample keeping access (%)")
    )
    rows.append(
        (
            "aged_55_plus_matched_pct",
            100 * d["our_age_55_plus"].mean(),
            "aged 55+ (our survey), matched (%)",
        )
    )
    rows.append(
        (
            "aged_55_plus_all_pct",
            100 * cbi["our_age_55_plus"].mean(),
            "aged 55+ (our survey), regression sample (%)",
        )
    )
    rows.append(
        (
            "male_matched_pct",
            100 * d["our_male"].mean(),
            "male (our survey), matched (%)",
        )
    )
    rows.append(
        (
            "male_all_pct",
            100 * cbi["our_male"].mean(),
            "male (our survey), regression sample (%)",
        )
    )
    rows.append(
        ("mean_index_all", cbi["cbi"].mean(), "mean benefits index, regression sample")
    )
    rows.append(
        ("mean_index_matched", d["cbi"].mean(), "mean benefits index, matched sample")
    )
    rows.append(
        (
            "ln_price_coef",
            beta[-1],
            "GDP-B logit coefficient on ln(price), matched sample",
        )
    )
    rows.append(
        (
            "ame_ln_price_accept",
            -ame[-1],
            "average marginal effect of ln(price) on accepting the offer (GDP-B Table 4 reports 0.084)",
        )
    )
    by_price = d.groupby("price")["keep"].mean()
    rows.append(
        (
            "keep_access_lowest_price_pct",
            100 * by_price.iloc[0],
            f"keeping access at ${by_price.index[0]:.0f} (%)",
        )
    )
    rows.append(
        (
            "keep_access_highest_price_pct",
            100 * by_price.iloc[-1],
            f"keeping access at ${by_price.index[-1]:.0f} (%)",
        )
    )

    # --- Weights, 29 items: the elements the constrained LS keeps
    rows.append(
        (
            "items_kept_n",
            len(kept),
            "items with a non-zero constrained LS weight (of 29)",
        )
    )
    rows.append(
        (
            "items_zero_n",
            len(constrained_items) - len(kept),
            "items the constrained LS sets to zero (of 29)",
        )
    )
    rows.append(
        (
            "items_kept_categories_n",
            len([k for k in kept if k in B2_PARTS]),
            "of which household activity categories",
        )
    )
    rows.append(
        (
            "items_kept_positive_n",
            len([k for k in kept if k in BENEFIT_INDICATORS]),
            "of which positive effects",
        )
    )
    rows.append(
        (
            "items_kept_negative_n",
            len([k for k in kept if k in HARM_INDICATORS]),
            "of which negative effects",
        )
    )
    rows.append(
        (
            "finances_ratio",
            constrained_items["b2_finances"] / 0.5,
            "constrained LS weight on usefulness in personal finances, relative to the index weight of 0.5",
        )
    )

    # --- Robustness: drop the other-race indicator from the GDP-B covariates
    rows.append(
        (
            "other_race_n",
            robustness["n_dropped"],
            "matched respondents of other race (kept, pooled with White)",
        )
    )
    rows.append(
        (
            "folds_not_converged_n",
            results["3 components"]["cv_not_converged"],
            f"of {FOLDS * REPEATS} cross-validation training sets whose GDP-B logit did not converge, all covariates",
        )
    )
    rows.append(
        (
            "no_other_race_folds_not_converged_n",
            robustness["3 components"]["cv_not_converged"],
            f"of {FOLDS * REPEATS}, without the other-race indicator",
        )
    )
    rows.append(
        (
            "no_other_race_corr_out_index",
            robustness["3 components"]["cv"]["CBI"],
            "out-of-sample correlation with GDP-B, benefits index, without the other-race indicator",
        )
    )
    rows.append(
        (
            "no_other_race_corr_out_three",
            robustness["3 components"]["cv"]["Constrained LS"],
            "the same, constrained LS, 3 components",
        )
    )
    rows.append(
        (
            "no_other_race_corr_out_items",
            robustness["29 items"]["cv"]["Constrained LS"],
            "the same, constrained LS, 29 items",
        )
    )

    # --- Constrained LS weights on all respondents (GDP-B regression table)
    for level in INDEX_ELEMENT_WEIGHTS:
        name = level.split()[0]  # "3" or "29"
        rows.append(
            (
                f"corr_with_index_{name}",
                np.corrcoef(indexes[level], indexes["CBI"])[0, 1],
                f"correlation of the constrained LS index ({level}) with the benefits index, all respondents",
            )
        )
    for model, name in [
        ("CBI", "index"),
        ("3 components", "three"),
        ("29 items", "items"),
    ]:
        fit = regressions[model]
        for regressor, short in [
            ("frequency=Multiple times a day", "daily"),
            ("race=Asian", "asian"),
            ("paid", "paid"),
            ("education=Graduate", "graduate"),
        ]:
            rows.append(
                (
                    f"{short}_abs_coef_{name}",
                    abs(fit.params[regressor]),
                    f"|{regressor}| coefficient, {model} (SD of the index)",
                )
            )
            rows.append(
                (f"{short}_p_{name}", fit.pvalues[regressor], f"its p-value, {model}")
            )
        for group, short in [
            ("Usage characteristics", "usage"),
            ("Household activity categories", "categories"),
        ]:
            rows.append(
                (
                    f"shapley_{short}_{name}_pct",
                    100 * shapley[model][group] / fit.rsquared,
                    f"share of R^2 from {group.lower()}, {model} (%)",
                )
            )

    # --- GDP-B logit on the matched sample: average marginal effects on keeping access
    for term, short in [
        ("female", "female"),
        ("race=asian", "asian"),
        ("work_use", "work_use"),
        ("paid_sub", "paid"),
    ]:
        rows.append(
            (
                f"ame_{short}",
                gdpb[term][0],
                f"average marginal effect of {term} on keeping access",
            )
        )
        rows.append((f"ame_{short}_p", gdpb[term][1], "its p-value"))
    return numbers_table(rows)


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    """Parse the command line, and check that the private inputs exist.

    Args:
        argv: The arguments (default: sys.argv).

    Returns:
        The options: sample, crosswalk, gdpb and out_dir. Exits if the GDP-B export or
        the crosswalk is not found.
    """
    p = argparse.ArgumentParser(
        description="GDP-B and the benefits index: validation of the index weights "
        "against GDP-B."
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=PROCESSED / "regression_sample.csv",
        help="regression sample to read (default: %(default)s)",
    )
    p.add_argument(
        "--crosswalk",
        type=Path,
        default=CROSSWALK_FILE,
        help="respondent_id to PROLIFIC_PID crosswalk (private, not in the repository; "
        "never commit it)",
    )
    p.add_argument(
        "--gdpb",
        type=Path,
        default=GDPB_FILE,
        help="GDP-B export (proprietary, not in the repository; never commit it)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS,
        help="outputs folder; results/composite_index/ goes under it (default: %(default)s)",
    )
    args = p.parse_args(argv)
    if not args.gdpb.is_file():
        p.exit(
            1,
            f"GDP-B data not found at {args.gdpb}. The GDP-B data are proprietary and not in "
            "the repository: pass your local copy with --gdpb PATH (or set GDPB_FILE in "
            "run_gdpb_validation.py).\n",
        )
    if not args.crosswalk.is_file():
        p.exit(
            1,
            f"Crosswalk not found at {args.crosswalk}. The respondent_id to PROLIFIC_PID "
            "crosswalk is private and not in the repository: pass your local copy with "
            "--crosswalk PATH (or set CROSSWALK_FILE in run_gdpb_validation.py).\n",
        )
    return args


def main(argv=None):
    """Compare the index with GDP-B and write results/ under --out-dir.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "composite_index"
    df = recode(
        pd.read_csv(args.sample, low_memory=False, float_precision="round_trip")
    )
    df = with_prolific_pid(df, args.crosswalk)
    cbi = cbi_items(df)
    gdpb = gdpb_november(args.gdpb, GDPB_SHEET)
    d, terms, n_both = matched_sample(cbi, gdpb)

    weights = all_weights(d, terms)
    robustness = robustness_weights(d, terms)
    indexes = constrained_indexes(cbi, weights)
    regressions, shapley = full_sample_regressions(df, indexes)
    numbers = quoted_numbers(
        len(df),
        gdpb,
        n_both,
        d,
        terms,
        cbi,
        weights,
        robustness,
        indexes,
        regressions,
        shapley,
        gdpb_logit(d, terms),
    )

    weights_table, fit = weights_results(weights, len(d))
    results.mkdir(parents=True, exist_ok=True)
    weights_table.to_csv(results / "gdpb_weights.csv", index=False)
    fit.to_csv(results / "gdpb_weights_fit.csv", index=False)
    coefficients, fit = model_tables(regressions, shapley)
    coefficients.to_csv(results / "gdpb_regression_coefficients.csv", index=False)
    fit.to_csv(results / "gdpb_regression_fit.csv", index=False)
    numbers.to_csv(results / "numbers_gdpb_validation.csv", index=False)

    print(
        f"GDP-B November export {len(gdpb):,}; in both surveys {n_both:,}; "
        f"with every covariate: N = {len(d):,}"
    )
    print(f"Keep access: {100 * d['keep'].mean():.1f}%; covariates: {len(terms)}")
    for level, r in weights.items():
        print(f"\n=== {level}")
        print(
            pd.DataFrame(
                r["weights"], index=[ITEM_LABELS[e][:55] for e in r["elements"]]
            )
            .round(3)
            .to_string()
        )
        for name, values in [("in sample", r["fit"]), ("out of sample", r["cv"])]:
            print(
                f"Corr. with GDP-B, {name}: "
                + ", ".join(f"{m} {c:.3f}" for m, c in values.items())
            )
        print(
            f"Cross-validation training sets whose GDP-B logit did not converge: "
            f"{r['cv_not_converged']} of {FOLDS * REPEATS}"
        )
    print(
        f"\nWithout the race=other indicator ({robustness['n_dropped']} respondents), out of sample: "
        + "; ".join(
            f"{level} "
            + ", ".join(f"{m} {c:.3f}" for m, c in robustness[level]["cv"].items())
            for level in INDEX_ELEMENT_WEIGHTS
        )
    )
    print(
        "All respondents: correlation with the benefits index: "
        + ", ".join(
            f"{m} {np.corrcoef(i, indexes['CBI'])[0, 1]:.3f}"
            for m, i in indexes.items()
            if m != "CBI"
        )
    )


if __name__ == "__main__":
    main()
