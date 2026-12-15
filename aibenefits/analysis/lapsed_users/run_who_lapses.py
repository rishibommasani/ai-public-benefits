"""Who lapses: do lapsed users differ from current users demographically?

One logistic regression: lapsed ~ demographic control block. Reports the aOR and 95% CI of
each level, and a joint Wald chi-square test per predictor (one coefficient for a binary
predictor), with BH q-values across the predictor tests.

Also the predictors of lapsing: a logistic regression of lapsed on the demographics and the
usage variables (most-used chatbot, tenure, chatbots tried, who pays, work use), reported as
average marginal effects in percentage points with 95% CIs (each level a discrete change
from its variable's reference level; delta method on the robust covariance; rows with a
missing predictor dropped). Use frequency and time per week are left
out because they define the lapsed and light-current groups.

The models use the model sample (lapsed_sample.csv); the unadjusted descriptives
(who_lapses_raw.csv) use the descriptive sample (core_sample_with_lapsed.csv).

Outputs (under --out-dir, in results/lapsed_users/): who_lapses_levels.csv, who_lapses_joint.csv,
who_lapses_raw.csv, predictors_of_lapsing_ame.csv, and numbers_who_lapses.csv (numbers the text
quotes that no other CSV holds: the quoted_numbers section), which
aibenefits/report/latex_macros/lapsed_users.py writes as LaTeX macros.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aibenefits.analysis.lapsed_users.data import complete_case, recode
from aibenefits.analysis.utils.recode import (
    CHATBOT_FIXED_EFFECTS,
    CHATBOT_KEYS,
    DEMOGRAPHIC_LABELS,
    DEMOGRAPHIC_VARIABLES,
    DEMOGRAPHICS,
    dummies,
    dummy_columns,
    group_options,
    is_option,
    option_number,
)
from aibenefits.analysis.utils.results import coefficient_table, numbers_table
from aibenefits.analysis.utils.stats import (
    add_q,
    blocks_of,
    design,
    fit_model,
    group_comparison,
    joint_tests,
)
from aibenefits.config import OUTPUTS, PROCESSED

# The demographic predictors, binary ones (single coefficient) after the multi-level ones
# (joint Wald test); labeled by utils.recode.DEMOGRAPHIC_LABELS
BINARY_PREDICTORS = ["hispanic", "other_language"]
PREDICTORS = [
    variable for variable in DEMOGRAPHIC_VARIABLES if variable not in BINARY_PREDICTORS
]
# Unadjusted descriptives for the same demographics (for the text's raw numbers)
RAW_ITEMS = [
    ("age_18_34", "Aged 18-34"),
    ("ba_plus", "Bachelor's or more"),
    ("party=Republican", "Republican"),
    ("income=100k+", "Income $100k+"),
    ("liberal", "Liberal (any)"),
    ("female", "Female"),
]
# Predictors of lapsing: the usage groupings, reference level first (USE_DURATION options)
TENURE = {"Under 1 year": [1, 2, 3], "1-2 years": [4], "More than 2 years": [5]}
N_TRIED = ["1", "2", "3 or more"]
LAPSING_PREDICTORS = [
    *DEMOGRAPHICS,
    "computer_occ",
    "not_working",
    *CHATBOT_FIXED_EFFECTS,
    *dummy_columns("tenure", TENURE),
    *dummy_columns("n_tried", N_TRIED),
    "pays",
    "employer",
    "work_use",
]


# ---------------------------------------------------------------- who lapses
def joint_table(fit):
    """One joint Wald test per predictor, with BH q-values across the predictors.

    Args:
        fit: The who-lapses logit.

    Returns:
        joint_tests (variable, label, statistic, df, p, n) with q, indexed by variable.
    """
    labels = {
        variable: DEMOGRAPHIC_LABELS[variable]
        for variable in PREDICTORS + BINARY_PREDICTORS
    }
    blocks = blocks_of(fit.params.index)
    tests = joint_tests(
        fit, {variable: blocks.get(variable, []) for variable in labels}
    )
    tests.insert(1, "label", tests["variable"].map(labels))
    return add_q(tests).set_axis(tests["variable"])


def raw_table(d):
    """The unadjusted shares of lapsed and current users, with Fisher's exact tests.

    Args:
        d: The recoded descriptive sample.

    Returns:
        One row per RAW_ITEMS item, indexed by its column: item, lapsed_pct, current_pct,
        lapsed_n, current_n, n_missing, p and q (BH across the items).
    """
    d = d.assign(
        liberal=is_option(d, "IDEOLOGY", [5, 6, 7])
    )  # slightly/somewhat/very liberal
    lapsed = d["lapsed"] == 1
    rows = [
        {
            "item": label,
            **group_comparison(
                d.loc[lapsed, col], d.loc[~lapsed, col], ("lapsed", "current")
            ),
        }
        for col, label in RAW_ITEMS
    ]
    return add_q(pd.DataFrame(rows, index=[col for col, _ in RAW_ITEMS]))


def run(d, s):
    """The who-lapses tables.

    Args:
        d: The recoded descriptive sample (or a subset of it), with `lapsed` 1/0: the
            unadjusted descriptives.
        s: The recoded model sample (or the matching subset): the logit.

    Returns:
        A dict: cc (complete cases of s), n_dropped, fit (the who-lapses logit), levels
        (the aOR of each level, coefficient_table; a level set aside for separation,
        stats.fit_logit, is "not estimable"), joint (joint_table) and raw (raw_table).
    """
    cc, n_dropped = complete_case(s)
    y, X = design(cc["lapsed"], cc, DEMOGRAPHICS)
    fit, set_aside = fit_model("logit", y, X)
    return dict(
        cc=cc,
        n_dropped=n_dropped,
        fit=fit,
        levels=coefficient_table(fit, set_aside),
        joint=joint_table(fit),
        raw=raw_table(d),
    )


# ---------------------------------------------------------------- predictors of lapsing
def lapsing_predictors(s):
    """The predictors of lapsing that the shared recode does not make.

    Args:
        s: The recoded model sample.

    Returns:
        {column: values}: computer_occ, not_working, pays (pays personally), employer (the
        employer pays for the most-used chatbot; 0 for a write-in "Other" chatbot, whose
        payer was not asked; chatbot=Other, which also pools Grok and Meta AI, is in the
        model) and the tenure and n_tried dummies;
        NaN where the answer is blank.

    Raises:
        ValueError: If a respondent tried none of the named chatbots (n_tried has no level for 0).
    """
    if (s["n_tried"] == 0).any():
        raise ValueError(
            "predictors of lapsing: a respondent tried none of the named chatbots; add a level for 0"
        )
    chatbot = option_number(s, "MOST_USED_CHATBOT")
    employer = pd.Series(np.nan, index=s.index)
    for number in CHATBOT_KEYS:
        employer = employer.mask(
            chatbot == number, is_option(s, f"PAID_USE_{number}", [2])
        )  # employer pays
    tenure = group_options(option_number(s, "USE_DURATION"), TENURE)
    out = {
        "computer_occ": s["OCCUPATION"]
        .eq("Computer Occupations")
        .astype(float)
        .where(s["OCCUPATION"].notna()),
        "not_working": is_option(s, "WORK_USE_MOST_USED", [4]),  # N/A, I am not working
        "pays": s["pays_personally"],
        "employer": employer.mask(s["chatbot"].eq("Other"), 0.0),
    }
    out.update(dummies(tenure, list(TENURE), "tenure"))
    out.update(
        dummies(pd.cut(s["n_tried"], [0, 1, 2, 5], labels=N_TRIED), N_TRIED, "n_tried")
    )
    return out


def marginal_effects(fit, scale=100):
    """Average marginal effects of a logit, with delta-method SEs on the robust covariance.

    Each level is a discrete change from its variable's reference level: every row is
    predicted with all the variable's dummies (stats.blocks_of) at 0 and then with only
    that level's at 1, the rest of the row as observed, and the difference averaged. A
    single 0/1 regressor is its own block. (statsmodels' get_margeff(dummy=True) changes
    one column with the variable's other dummies as observed, which for a multi-level
    variable is not a level-vs-reference contrast.)

    Args:
        fit: A logit fit from stats.fit_model, every regressor 0/1.
        scale: Multiplies the effects, SEs and CIs (100: percentage points).

    Returns:
        A DataFrame with one row per regressor: term, estimate, se, z, p, ci_lo, ci_hi and n.

    Raises:
        ValueError: If a regressor is not 0/1.
    """
    X = pd.DataFrame(fit.model.exog, columns=fit.model.exog_names)
    b, cov = fit.params.to_numpy(), fit.cov_params().to_numpy()
    blocks = blocks_of(X.columns)
    if bad := [
        term
        for terms in blocks.values()
        for term in terms
        if not X[term].isin([0.0, 1.0]).all()
    ]:
        raise ValueError(
            f"marginal effects: regressors not 0/1 {bad}; only discrete changes are computed"
        )
    z_crit = stats.norm.ppf(0.975)
    rows = []
    for terms in blocks.values():
        for term in terms:
            X0 = X.copy()
            X0[terms] = 0.0
            X1 = X0.copy()
            X1[term] = 1.0
            p0, p1 = fit.model.cdf(X0.to_numpy() @ b), fit.model.cdf(X1.to_numpy() @ b)
            estimate = np.mean(p1 - p0)
            gradient = (p1 * (1 - p1)) @ X1.to_numpy() / len(X) - (
                p0 * (1 - p0)
            ) @ X0.to_numpy() / len(X)
            se = float(np.sqrt(gradient @ cov @ gradient))
            z = estimate / se
            rows.append(
                {
                    "term": term,
                    "estimate": scale * estimate,
                    "se": scale * se,
                    "z": z,
                    "p": 2 * stats.norm.sf(abs(z)),
                    "ci_lo": scale * (estimate - z_crit * se),
                    "ci_hi": scale * (estimate + z_crit * se),
                }
            )
    return pd.DataFrame(rows).assign(n=int(fit.nobs))


def predictors_of_lapsing(s):
    """Average marginal effects of the demographics and usage variables on lapsing.

    Args:
        s: The recoded model sample.

    Returns:
        (the marginal effects: marginal_effects with variable and level, in percentage
        points except z and p (nominal); the logit fit).

    Raises:
        RuntimeError: If a level is set aside for separation (a marginal effect needs every
            level in the model).
    """
    data = s.assign(**lapsing_predictors(s))
    y, X = design(data["lapsed"], data, LAPSING_PREDICTORS)
    fit, set_aside = fit_model("logit", y, X)
    if set_aside:
        raise RuntimeError(
            f"predictors of lapsing: separated levels {[r['term'] for r in set_aside]}; "
            "merge levels before computing marginal effects"
        )
    effects = marginal_effects(fit)
    variable_level = [
        term.split("=", 1) if "=" in term else [term, None] for term in effects["term"]
    ]
    effects.insert(1, "variable", [variable for variable, _ in variable_level])
    effects.insert(2, "level", [level for _, level in variable_level])
    return effects, fit


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/lapsed_users/numbers_who_lapses.csv; aibenefits/report/latex_macros/lapsed_users.py
# formats them as LaTeX macros. Nothing else in this file reads them.
def quoted_numbers(res, fit):
    """The numbers the text quotes that are not a cell of a results CSV.

    Args:
        res: run()'s tables (the who-lapses model and its complete cases).
        fit: predictors_of_lapsing()'s logit fit.

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    cc, joint = res["cc"], res["joint"]

    # --- Model samples (lapsed regression sample, complete cases)
    rows.append(
        (
            "demographic_model_lapsed_n",
            int(cc["lapsed"].sum()),
            "lapsed users in the models with the demographic controls",
        )
    )
    rows.append(
        (
            "demographic_model_current_n",
            int((cc["lapsed"] == 0).sum()),
            "current users in the models with the demographic controls",
        )
    )
    lapsed = int(fit.model.endog.sum())
    rows.append(
        (
            "predictors_model_lapsed_n",
            lapsed,
            "lapsed users in the predictors-of-lapsing model",
        )
    )
    rows.append(
        (
            "predictors_model_current_n",
            int(fit.nobs) - lapsed,
            "current users in the predictors-of-lapsing model",
        )
    )

    # --- Who lapses: the joint tests the text groups together
    rows.append(
        (
            "other_joint_min_q",
            joint.loc[["gender", "race", "hispanic", "other_language"], "q"].min(),
            "lowest BH q of the joint tests of gender, race, Hispanic origin and household language",
        )
    )
    return numbers_table(rows)


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    """The command-line options.

    Args:
        argv: The arguments (default: sys.argv).

    Returns:
        The parsed options: descriptive_sample, sample and out_dir.
    """
    p = argparse.ArgumentParser(
        description="Who lapses: logit of lapsed on the demographic controls."
    )
    p.add_argument(
        "--descriptive-sample",
        type=Path,
        default=PROCESSED / "core_sample_with_lapsed.csv",
        help="sample of the descriptive statistics (default: %(default)s)",
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=PROCESSED / "lapsed_sample.csv",
        help="sample of the models (default: %(default)s)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS,
        help="outputs folder; results/lapsed_users/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Fit the who-lapses models and write their tables.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "lapsed_users"
    d = recode(
        pd.read_csv(
            args.descriptive_sample, low_memory=False, float_precision="round_trip"
        )
    )
    s = recode(pd.read_csv(args.sample, low_memory=False, float_precision="round_trip"))
    res = run(d, s)
    effects, fit = predictors_of_lapsing(s)

    results.mkdir(parents=True, exist_ok=True)
    res["levels"].to_csv(results / "who_lapses_levels.csv", index=False)
    res["joint"].to_csv(results / "who_lapses_joint.csv", index=False)
    res["raw"].to_csv(results / "who_lapses_raw.csv", index_label="variable")
    effects.to_csv(results / "predictors_of_lapsing_ame.csv", index=False)
    numbers = quoted_numbers(res, fit)
    numbers.to_csv(results / "numbers_who_lapses.csv", index=False)

    cc = res["cc"]
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", "{:.3f}".format)
    print(
        f"Who-lapses complete-case n = {len(cc)} of {len(s)} (dropped {res['n_dropped']}; "
        f"lapsed in sample = {int(cc['lapsed'].sum())})\n"
    )
    print(
        "=== Joint tests per predictor (BH-corrected q within the who-lapses family) ==="
    )
    print(res["joint"].to_string(index=False))
    print("\n=== Adjusted odds ratios per level (nominal p) ===")
    print(res["levels"].to_string(index=False))
    print(
        f"\n=== Unadjusted, descriptive sample n = {len(d)} (Fisher's exact, BH across the items) ==="
    )
    print(res["raw"].to_string(index=False))
    print(
        f"\n=== Predictors of lapsing: average marginal effects (pp), n = {int(fit.nobs)} of {len(s)} ==="
    )
    print(effects.round(3).to_string(index=False))
    print(f"pseudo R2 = {fit.prsquared:.3f}, LLR p = {fit.llr_pvalue:.2e}")
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
