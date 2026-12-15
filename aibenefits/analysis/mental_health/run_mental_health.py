"""Chatbot use for emotional and mental health (EMH): who uses it, what it replaced, its effects.

Four analyses, each writing its CSVs to results/mental_health/<analysis>/ under --out-dir:

  emh_predictors           who uses a chatbot for EMH: descriptives of users and non-users,
                           unadjusted tests, nested logistic regressions
  substitutes              what EMH users did before chatbots, and how it compares with the
                           other domains they use (exact McNemar tests)
  benefit_harm_predictors  who reports each EMH benefit and harm: descriptives, unadjusted
                           tests, nested logistic regressions
  benefit_harm_coupling    how often the EMH benefits and harms are reported and how they
                           co-occur: frequencies, co-occurrence and combinations (also
                           within EMH users), Fisher's exact tests, logits of each harm on
                           the benefits

The descriptive statistics and unadjusted tests use the core sample (core_sample.csv); the
logistic regressions use the regression sample (regression_sample.csv). Logistic regressions
have robust (sandwich) SEs and the shared separation rule (utils/stats.py); nested
specifications are fitted on the complete cases of the fullest one.

The numbers the text quotes are cells of these CSVs or rows of
results/mental_health/numbers_mental_health.csv (the quoted_numbers section), which
aibenefits/report/latex_macros/mental_health.py writes as LaTeX macros.
"""

import argparse
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

from aibenefits.analysis.mental_health.data import (
    EMH_BENEFIT_COLS,
    EMH_COLS,
    EMH_DOMAIN,
    EMH_HARM_COLS,
    EMH_USE_COL,
    recode,
)
from aibenefits.analysis.utils.recode import (
    CHATBOT_FIXED_EFFECTS,
    DEMOGRAPHIC_VARIABLES,
    DOMAIN_INDICATORS,
    DOMAIN_KEYS,
    SUBSTITUTE_KEYS,
    USAGE,
)
from aibenefits.analysis.utils.results import coefficient_table, crosstab, numbers_table
from aibenefits.analysis.utils.stats import (
    add_q,
    bh,
    blocks_of,
    contingency_test,
    design,
    fit_model,
    fit_nested,
    joint_tests,
)
from aibenefits.config import OUTPUTS, PROCESSED
from aibenefits.sample.codebook import SUBSTITUTES_LABELS

# The variables behind the shared chatbot and usage dummies (the demographic ones are
# utils.recode.DEMOGRAPHIC_VARIABLES)
CHATBOT = list(blocks_of(CHATBOT_FIXED_EFFECTS))
USAGE_VARIABLES = list(blocks_of(USAGE))
# The household activity categories other than EMH, which enter as one block and are
# tested jointly, as in composite_index
CATEGORIES = "categories"
NON_EMH_DOMAINS = [column for column in DOMAIN_INDICATORS if column != EMH_USE_COL]
GROUPS = {CATEGORIES: NON_EMH_DOMAINS}
# The BH family of the likelihood ratio tests of the nested specifications
LR_FAMILY = "Nested LR tests"
# The column recording each row's outcome in the EMH-use and benefit/harm tables
OUTCOME_KEY = "emh_outcome"


# ---------------------------------------------------------------- descriptives
def summarize_df(df):
    """Summarize every column of a DataFrame.

    Bool, non-numeric and numeric 0/1 columns are categorical; numeric 0/1 columns always
    report both levels 0 and 1, even when one has no rows. Every statistic is over the
    non-missing values (the shared rule, utils/recode.py), so the levels sum to 100%, and
    `missing` counts the missing ones; SD is the sample SD (ddof=1).

    Args:
        df: The columns to summarize.

    Returns:
        A DataFrame: variable, type, level, n, percent (categorical levels), mean and sd
        (continuous columns) and missing.
    """
    rows = []
    columns = ["variable", "type", "level", "n", "percent", "mean", "sd", "missing"]
    for name, s in df.items():
        if is_bool_dtype(s) or not is_numeric_dtype(s):
            kind = "categorical"
        elif s.notna().any() and s.dropna().isin([0, 1]).all():
            kind = "categorical"
            s = pd.Series(pd.Categorical(s, categories=[0, 1]), index=s.index)
        else:
            kind = "continuous"
        base = {"variable": name, "type": kind, "missing": int(s.isna().sum())}
        if kind == "categorical":
            for level, count in s.value_counts(sort=False).items():
                rows.append(
                    {
                        **base,
                        "level": level,
                        "n": int(count),
                        "percent": 100 * count / s.count()
                        if s.count()
                        else float("nan"),
                    }
                )
        else:
            numeric = pd.to_numeric(s, errors="raise")
            rows.append(
                {
                    **base,
                    "n": int(numeric.count()),
                    "mean": numeric.mean(),
                    "sd": numeric.std(ddof=1),
                }
            )
    return pd.DataFrame(rows, columns=columns)


def group_descriptives(df, groups, predictors):
    """summarize_df of the predictors in each group, side by side.

    Args:
        df: The recoded core sample.
        groups: {group: boolean mask}.
        predictors: The columns to summarize.

    Returns:
        A DataFrame indexed by variable, type and level, with the summary columns of each
        group suffixed by its name (n_<group>, percent_<group>, ...).
    """
    summaries = {
        group: summarize_df(df.loc[mask, predictors]).set_index(
            ["variable", "type", "level"]
        )
        for group, mask in groups.items()
    }
    desc = pd.concat(summaries, axis=1)
    desc.columns = [f"{stat}_{group}" for group, stat in desc.columns]
    return desc


def effect_frequency(d):
    """How often each EMH benefit and harm is reported.

    Each item is over its question's valid answers (the shared rule, utils/recode.py: a
    blank answer, or one failing a quality check, is counted in n_missing).

    Args:
        d: The respondents (the recoded core sample, or a group of it).

    Returns:
        A DataFrame indexed by item (EMH_COLS): count, pct, share, n and n_missing.
    """
    freq = d[EMH_COLS].sum().to_frame("count")
    freq["share"] = freq["count"] / d[EMH_COLS].count()
    freq["pct"] = (freq["share"] * 100).round(1)
    freq["n"] = d[EMH_COLS].count()
    freq["n_missing"] = d[EMH_COLS].isna().sum()
    return freq[["count", "pct", "share", "n", "n_missing"]].rename_axis("item")


def effect_cooccurrence(d):
    """How often each EMH benefit is reported with each EMH harm.

    Args:
        d: The respondents, all with valid positive and negative effects answers.

    Returns:
        A DataFrame indexed by benefit (EMH_BENEFIT_COLS), with columns (harm, statistic)
        for each harm of EMH_HARM_COLS: count, pct (of d) and pct_within_benefit (of those
        reporting the benefit).
    """
    B, H = d[EMH_BENEFIT_COLS], d[EMH_HARM_COLS]
    counts = B.T @ H
    return (
        pd.concat(
            {
                "count": counts,
                "pct": counts / len(d) * 100,
                "pct_within_benefit": counts.div(B.sum(), axis=0) * 100,
            },
            axis=1,
        )
        .swaplevel(axis=1)
        .sort_index(axis=1, level=0, sort_remaining=False)
        .rename_axis(index="benefit")
    )


def effect_combination(d):
    """Mutually exclusive combinations of any EMH benefit and any EMH harm.

    Args:
        d: The respondents, all with valid positive and negative effects answers.

    Returns:
        A DataFrame indexed by combination (benefit_only, both, harm_only, neither):
        count, pct, share, left_share (where it starts in a stacked bar, in this order)
        and n.
    """
    any_b = d[EMH_BENEFIT_COLS].astype(bool).any(axis=1)
    any_h = d[EMH_HARM_COLS].astype(bool).any(axis=1)
    combination = pd.Series(
        {
            "benefit_only": int((any_b & ~any_h).sum()),
            "both": int((any_b & any_h).sum()),
            "harm_only": int((~any_b & any_h).sum()),
            "neither": int((~any_b & ~any_h).sum()),
        },
        name="count",
    ).to_frame()
    combination["share"] = combination["count"] / len(d)
    combination["pct"] = (combination["share"] * 100).round(1)
    combination["left_share"] = combination["share"].cumsum() - combination["share"]
    combination["n"] = len(d)
    return combination[["count", "pct", "share", "left_share", "n"]].rename_axis(
        "combination"
    )


def categorical_levels(series):
    """The levels and reference level of a categorical covariate.

    Categorical covariates are pandas Categoricals (reference: the first category), bools
    (reference: False) and numeric 0/1 columns (reference: 0).

    Args:
        series: A covariate.

    Returns:
        (levels, reference level), or None for a covariate that is not categorical.
    """
    if isinstance(series.dtype, pd.CategoricalDtype):
        levels = list(series.cat.categories)
        return levels, levels[0]
    if is_bool_dtype(series):
        return [False, True], False
    if (
        is_numeric_dtype(series)
        and series.notna().any()
        and series.dropna().isin([0, 1]).all()
    ):
        return [0, 1], 0
    return None


def add_level_rates(desc, df, n_yes, n_no, by=None):
    """Add each categorical level's outcome rate and its difference from the reference.

    The reference level is the one the logistic regression uses (categorical_levels).
    Rates are row percentages: the share of the level with the outcome; continuous rows
    get neither.

    Args:
        desc: Descriptives indexed by [by,] variable, type, level, with the count columns
            n_yes and n_no (group_descriptives).
        df: The recoded sample the descriptives were computed from.
        n_yes: The column counting respondents in the level with the outcome.
        n_no: The column counting respondents in the level without the outcome.
        by: The index level grouping separate outcomes (e.g. "outcome"), if any.

    Returns:
        desc with percent_outcome, ref_level and diff_from_ref_pp (percentage points) added.
    """
    d = desc.reset_index()
    is_cat = d["type"] == "categorical"
    refs = {
        var: categorical_levels(df[var])[1]
        for var in d.loc[is_cat, "variable"].unique()
    }
    d["percent_outcome"] = (100 * d[n_yes] / (d[n_yes] + d[n_no])).where(is_cat)
    # Bool levels can come out as 0/1 after concatenation; False == 0 still matches,
    # and ref_level is copied from the matched row so it is written like `level`
    is_ref = is_cat & (d["level"] == d["variable"].map(refs))
    keys = ([by] if by else []) + ["variable"]
    ref = d.loc[is_ref, keys + ["level", "percent_outcome"]].rename(
        columns={"level": "ref_level", "percent_outcome": "ref_rate"}
    )
    ref = d[keys].merge(ref, on=keys, how="left")
    d["ref_level"] = ref["ref_level"].to_numpy()
    d["diff_from_ref_pp"] = (d["percent_outcome"] - ref["ref_rate"].to_numpy()).where(
        is_cat & d["level"].notna()
    )
    return d.set_index(desc.index.names)


def _as_text(values):
    """Values as text, missing values left missing.

    Args:
        values: A Series.

    Returns:
        The Series with every non-missing value converted by str.
    """
    return values.map(lambda v: v if pd.isna(v) else str(v))


def significant_level_diffs(desc, terms, demographics, alpha=0.05):
    """Rate differences from the reference level, for the levels of significant covariates.

    Rows are the non-reference categorical levels with a rate difference (add_level_rates)
    of every covariate whose joint test in the model has q < alpha, ordered by each
    level's first appearance in the descriptives. Continuous covariates have no rate per
    level and are dropped. A column of a GROUPS block (a household activity category) is
    a 0/1 variable in the descriptives but a level of its block in the model, so its row
    is written as the model has it: variable the block, level the column, ref_level "Not
    used".

    Args:
        desc: Descriptives with emh_outcome, variable, level, ref_level, percent_outcome
            and diff_from_ref_pp (indexed or as columns).
        terms: Logistic regression terms with emh_outcome, variable, level, estimate, p
            and q_joint (nested_logits).
        demographics: The demographic covariates; the other covariates are usage.
        alpha: The significance threshold of the covariate's q.

    Returns:
        One row per outcome and level: emh_outcome, group ("demographics" or "usage"),
        variable, level, ref_level, rate_pct and ref_rate_pct (% with the outcome in the
        level and in the reference level), diff_pp, estimate (the aOR), p (the level's,
        nominal) and q_joint (its covariate's joint test).
    """
    d = desc.reset_index()
    d["level"], d["ref_level"] = _as_text(d["level"]), _as_text(d["ref_level"])
    keys = ["emh_outcome", "variable"]
    ref = d.loc[d["level"] == d["ref_level"], keys + ["percent_outcome"]].rename(
        columns={"percent_outcome": "ref_rate_pct"}
    )
    d = d.merge(ref, on=keys, how="left")
    diffs = d[d["diff_from_ref_pp"].notna() & (d["level"] != d["ref_level"])].rename(
        columns={"percent_outcome": "rate_pct", "diff_from_ref_pp": "diff_pp"}
    )

    # Order rows as the variables and levels first appear, across all outcomes
    order = {k: i for i, k in enumerate(dict.fromkeys(zip(d["variable"], d["level"])))}
    diffs["order"] = [order[k] for k in zip(diffs["variable"], diffs["level"])]

    # A category's row (its level 1) as its block's level in the model
    group_of = {
        column: group for group, columns in GROUPS.items() for column in columns
    }
    grouped = diffs["variable"].isin(group_of)
    diffs.loc[grouped, "level"] = diffs.loc[grouped, "variable"]
    diffs.loc[grouped, "ref_level"] = "Not used"
    diffs.loc[grouped, "variable"] = diffs.loc[grouped, "variable"].map(group_of)

    # A 0/1 covariate's model term has no level, so it matches on the variable alone
    categorical = set(terms.loc[terms["level"].notna(), "variable"])
    key = diffs["level"].where(diffs["variable"].isin(categorical), "")
    by_term = terms.assign(key=_as_text(terms["level"]).fillna("")).set_index(
        ["emh_outcome", "variable", "key"]
    )
    index = pd.MultiIndex.from_arrays([diffs["emh_outcome"], diffs["variable"], key])
    for column in ["estimate", "p", "q_joint"]:
        diffs[column] = by_term[column].reindex(index).to_numpy()
    diffs["group"] = np.where(
        diffs["variable"].isin(demographics), "demographics", "usage"
    )
    diffs = diffs[diffs["q_joint"] < alpha].sort_values(by="order", kind="stable")
    columns = [
        "emh_outcome",
        "group",
        "variable",
        "level",
        "ref_level",
        "rate_pct",
        "ref_rate_pct",
        "diff_pp",
        "estimate",
        "p",
        "q_joint",
    ]
    return diffs[columns].reset_index(drop=True)


def _categorical_predictors(df, predictors):
    """The categorical predictors of an unadjusted test, each with its levels and rows.

    Continuous predictors (categorical_levels is None) are skipped, and respondents
    missing a predictor are left out of its rows.

    Args:
        df: The respondents.
        predictors: Predictor columns.

    Yields:
        (variable, levels with the reference first, a boolean Series of the rows where
        the variable is present).
    """
    for variable in predictors:
        coding = categorical_levels(df[variable])
        if coding is not None:
            yield variable, coding[0], df[variable].notna()


def level_tests(df, outcome, predictors):
    """Unadjusted Fisher's exact test of each predictor level against a 0/1 outcome.

    Each level is tested by the 2 x 2 of being in the level (vs any other level) by having
    the outcome (vs not). A two-level predictor is tested once, for its non-reference level
    (categorical_levels); a continuous one is skipped. Respondents missing the predictor
    are left out of its tests.

    Args:
        df: The respondents.
        outcome: The 0/1 outcome column.
        predictors: Predictor columns.

    Returns:
        A DataFrame with one row per level: variable, level, n_level_outcome,
        n_level_no_outcome, estimate (the odds ratio), p (nominal) and n.
    """
    rows = []
    for variable, all_levels, present in _categorical_predictors(df, predictors):
        levels = all_levels[1:] if len(all_levels) == 2 else all_levels
        has_outcome = df.loc[present, outcome] == 1
        for level in levels:
            in_level = df.loc[present, variable] == level
            table = [
                [(in_level & has_outcome).sum(), (in_level & ~has_outcome).sum()],
                [(~in_level & has_outcome).sum(), (~in_level & ~has_outcome).sum()],
            ]
            odds_ratio, p = stats.fisher_exact(table)
            rows.append(
                {
                    "variable": variable,
                    "level": str(level),
                    "n_level_outcome": int(table[0][0]),
                    "n_level_no_outcome": int(table[0][1]),
                    "estimate": odds_ratio,
                    "p": p,
                    "n": int(present.sum()),
                }
            )
    return pd.DataFrame(rows)


def predictor_tests(df, outcome, predictors):
    """One unadjusted test of each categorical predictor against a 0/1 outcome.

    The levels x outcome table of counts gets contingency_test's shared rule. A
    continuous predictor is skipped; respondents missing the predictor are left out of
    its test.

    Args:
        df: The respondents.
        outcome: The 0/1 outcome column.
        predictors: Predictor columns.

    Returns:
        A DataFrame with one row per predictor: variable, n_levels, p and n.
    """
    rows = []
    for variable, _, present in _categorical_predictors(df, predictors):
        table = pd.crosstab(
            df.loc[present, variable].astype(str), df.loc[present, outcome].astype(int)
        )
        table = table.reindex(columns=[0, 1], fill_value=0)
        rows.append(
            {
                "variable": variable,
                "n_levels": len(table),
                "p": contingency_test(table.to_numpy()),
                "n": int(present.sum()),
            }
        )
    return pd.DataFrame(rows)


def unadjusted_tests(df, outcomes, predictors):
    """One unadjusted test per outcome and predictor, and each level's Fisher's exact test.

    Each outcome's tests use the respondents with a valid answer to it.

    Args:
        df: The recoded core sample.
        outcomes: The 0/1 outcome columns.
        predictors: The predictor columns.

    Returns:
        (contingency: predictor_tests with q, BH across all outcomes and predictors;
        fisher: level_tests, nominal p).
    """
    contingency = pd.concat(
        [
            predictor_tests(df[df[o].notna()], o, predictors).assign(**{OUTCOME_KEY: o})
            for o in outcomes
        ],
        ignore_index=True,
    )
    fisher = pd.concat(
        [
            level_tests(df[df[o].notna()], o, predictors).assign(**{OUTCOME_KEY: o})
            for o in outcomes
        ],
        ignore_index=True,
    )
    first = [OUTCOME_KEY]
    return (
        add_q(contingency[first + [c for c in contingency if c not in first]]),
        fisher[first + [c for c in fisher if c not in first]],
    )


# ---------------------------------------------------------------- models
def nested_specifications(controls):
    """The nested specifications of composite_index and developers, without the EMH category.

    Args:
        controls: The covariates of specification (1).

    Returns:
        {"1": controls, "2": + usage, "3": + the other household activity categories}.
    """
    return {
        "1": controls,
        "2": controls + USAGE_VARIABLES,
        "3": controls + USAGE_VARIABLES + [CATEGORIES],
    }


def design_columns(df, covariates):
    """The design columns of the covariates.

    Args:
        df: A recoded sample.
        covariates: Covariates, each a column, a variable whose dummies (variable=level)
            are columns of df, or a name in GROUPS.

    Returns:
        The columns, in covariate order: a categorical's dummies, a group's columns, or
        the column itself.
    """
    blocks = {**blocks_of(df.columns), **GROUPS}
    return [
        c
        for cov in covariates
        for c in blocks[cov]
        if c != cov or len(blocks[cov]) == 1
    ]


def term_rows(fit, set_aside, columns):
    """A logit's terms in design order, the levels set aside for separation in place.

    Args:
        fit: A logit from stats.fit_model.
        set_aside: Its levels set aside for separation (a "not estimable" row each).
        columns: The design columns it was fitted on (design_columns).

    Returns:
        coefficient_table of the terms, a GROUPS column a level of its group.
    """
    kept = set(fit.model.exog_names) | {r["term"] for r in set_aside}
    return coefficient_table(
        fit, set_aside, terms=[c for c in columns if c in kept], groups=GROUPS
    )


def joint_table(fit, covariates):
    """One joint Wald test per covariate of a fit.

    Args:
        fit: A logit from stats.fit_model.
        covariates: Its covariates (design_columns).

    Returns:
        stats.joint_tests: variable, statistic, df, p and n.
    """
    blocks = {**blocks_of(fit.params.index), **GROUPS}
    return joint_tests(fit, {cov: blocks.get(cov, []) for cov in covariates})


def lr_test(small, big, refit):
    """Likelihood ratio test of a maximum-likelihood fit against the one nested in it.

    LR = 2 (log L big - log L small), chi-square with df the difference in the number of
    estimated coefficients. Classical, not robust. Both fits must be on the same rows: if
    the big model set aside more respondents for separation (stats.fit_logit), the small
    model is refitted on the big model's rows, for this test only.

    Args:
        small: The nested fit.
        big: The fit it is nested in.
        refit: A function from row labels to the small model fitted on those rows (called
            only when the two fits are on different rows).

    Returns:
        (statistic, df, p, n), n the rows in both fits.

    Raises:
        RuntimeError: If the fits are on different rows and refitting does not put them
            on the same ones.
    """
    rows = big.model.data.row_labels
    if not small.model.data.row_labels.equals(rows):
        small = refit(rows)
    if not small.model.data.row_labels.equals(rows):
        raise RuntimeError("LR test: the models are not fitted on the same respondents")
    statistic = 2 * (big.llf - small.llf)
    df = int(round(big.df_model - small.df_model))
    return statistic, df, stats.chi2.sf(statistic, df), int(big.nobs)


def refit_logit(df, outcome, columns, rows):
    """A logit refitted on some of the rows, for a likelihood ratio test.

    Args:
        df: The sample.
        outcome: The 0/1 outcome column.
        columns: The design columns.
        rows: The row labels to fit on.

    Returns:
        The fit.
    """
    data = df.loc[rows]
    y, X = design(data[outcome], data, columns)
    return fit_model("logit", y, X)[0]


def nested_logits(s, outcomes, specifications, families):
    """Fit each outcome on nested specifications; BH by covariate block, as in composite_index.

    The tests corrected are one joint Wald test per covariate and outcome in the fullest
    specification (the last), each in the family of its covariate, and the likelihood
    ratio test of each specification against the one before it, one more family. Each
    family pools the outcomes. The odds ratios carry their nominal p; the smaller
    specifications' covariates are not tested.

    Args:
        s: The recoded regression sample.
        outcomes: 0/1 outcome columns, each fitted separately.
        specifications: {name: covariates}, each nested in the next.
        families: {family: covariates}, a family for every covariate of the fullest
            specification.

    Returns:
        (models: {name: one row per outcome and term, term_rows with emh_outcome, model
        and q_joint, the covariate's joint-test q, NaN outside the fullest
        specification}; tests: one row per outcome and test: emh_outcome, model, family,
        test (the covariate, or "likelihood ratio"), statistic, df, p, n and q).
    """
    columns = {
        name: design_columns(s, covariates)
        for name, covariates in specifications.items()
    }
    names = list(specifications)
    fullest = names[-1]
    family_of = {
        cov: family for family, covariates in families.items() for cov in covariates
    }
    models, tests = {name: [] for name in names}, []
    for outcome in outcomes:
        fits = fit_nested("logit", s[outcome], s, columns)
        for name, (fit, set_aside) in fits.items():
            models[name].append(
                term_rows(fit, set_aside, columns[name]).assign(
                    **{OUTCOME_KEY: outcome, "model": name}
                )
            )
        for r in joint_table(fits[fullest][0], specifications[fullest]).itertuples(
            index=False
        ):
            tests.append(
                {
                    OUTCOME_KEY: outcome,
                    "model": fullest,
                    "family": family_of[r.variable],
                    "test": r.variable,
                    "statistic": r.statistic,
                    "df": r.df,
                    "p": r.p,
                    "n": r.n,
                }
            )
        for small, big in zip(names, names[1:]):
            refit = partial(refit_logit, s, outcome, columns[small])
            statistic, df, p, n = lr_test(fits[small][0], fits[big][0], refit=refit)
            tests.append(
                {
                    OUTCOME_KEY: outcome,
                    "model": f"{big} vs {small}",
                    "family": LR_FAMILY,
                    "test": "likelihood ratio",
                    "statistic": statistic,
                    "df": df,
                    "p": p,
                    "n": n,
                }
            )
    tests = add_q(pd.DataFrame(tests), by="family")
    q = tests.loc[tests["family"] != LR_FAMILY, [OUTCOME_KEY, "test", "q"]].rename(
        columns={"test": "variable", "q": "q_joint"}
    )
    first = [OUTCOME_KEY, "model"]
    for name in names:
        table = pd.concat(models[name], ignore_index=True)
        table = table[first + [c for c in table if c not in first]]
        if name == fullest:
            models[name] = table.merge(q, on=[OUTCOME_KEY, "variable"], how="left")
        else:
            models[name] = table.assign(q_joint=np.nan)
    return models, tests


def logits_by_adjustment(s, outcomes, covariates, adjustments, outcome_key):
    """Fit each outcome on the covariates plus each adjustment set; BH within each set.

    The tests corrected are one joint Wald test per covariate and outcome, and the family
    is every outcome and covariate of the set; the adjustment set's own covariates are
    tested but not corrected (q NaN), so that every set corrects the same tests. The level
    odds ratios carry their nominal p. Every set is fitted on the rows with all the sets' covariates present, so the
    adjusted and unadjusted odds ratios compare the same respondents.

    Args:
        s: The recoded regression sample.
        outcomes: 0/1 outcome columns, each fitted separately.
        covariates: The covariates of every model.
        adjustments: {name: extra covariates}, each nested in the next.
        outcome_key: The column recording each row's outcome.

    Returns:
        {name: (terms: one row per outcome and term, term_rows with outcome_key and
        q_joint, its covariate's joint-test q; joint: one row per outcome and covariate,
        joint_table with outcome_key and q)}.
    """
    specifications = {name: covariates + extra for name, extra in adjustments.items()}
    columns = {name: design_columns(s, covs) for name, covs in specifications.items()}
    fits = {
        outcome: fit_nested("logit", s[outcome], s, columns) for outcome in outcomes
    }
    out = {}
    for name, covs in specifications.items():
        terms = pd.concat(
            [
                term_rows(*fits[o][name], columns[name]).assign(**{outcome_key: o})
                for o in outcomes
            ],
            ignore_index=True,
        )
        joint = pd.concat(
            [
                joint_table(fits[o][name][0], covs).assign(**{outcome_key: o})
                for o in outcomes
            ],
            ignore_index=True,
        )
        joint = joint[[outcome_key] + [c for c in joint if c != outcome_key]]
        joint["q"] = bh(joint["p"].where(joint["variable"].isin(covariates)))
        terms = terms[[outcome_key] + [c for c in terms if c != outcome_key]].merge(
            joint[[outcome_key, "variable", "q"]].rename(columns={"q": "q_joint"}),
            on=[outcome_key, "variable"],
            how="left",
        )
        out[name] = (terms, joint)
    return out


# ---------------------------------------------------------------- analyses
def emh_predictors(d, s):
    """Who uses a chatbot for emotional or mental health.

    Predictor descriptives for EMH users and non-users, with level rates and differences
    (add_level_rates); an unadjusted test of each predictor against EMH use, BH across
    predictors, with each level's Fisher's exact test at nominal p (both on the core
    sample); and logistic regressions of EMH use on the nested specifications of
    composite_index without the EMH category (nested_specifications): (1) demographics and
    chatbot, (2) + usage, (3) + the other household activity categories. One joint Wald
    test per covariate in (3) (the categories one block), BH within the user features
    (demographics, chatbot) and within the usage features (usage, categories); the
    likelihood ratio tests of (2) vs (1) and (3) vs (2) are one more family (nested_logits;
    regression sample).

    Args:
        d: The recoded core sample (descriptives, unadjusted tests).
        s: The recoded regression sample (logistic regressions).

    Returns:
        {file name: table}: descriptives_by_emh_use, contingency, fisher,
        logreg_model_1/2/3, logreg_tests and significant_level_diffs.
    """
    specifications = nested_specifications(DEMOGRAPHIC_VARIABLES + CHATBOT)
    families = {
        "User features": DEMOGRAPHIC_VARIABLES + CHATBOT,
        "Usage features": USAGE_VARIABLES + [CATEGORIES],
    }
    # The covariates of (3)
    predictors = DEMOGRAPHIC_VARIABLES + CHATBOT + USAGE_VARIABLES + NON_EMH_DOMAINS
    desc = group_descriptives(
        d,
        {"emh_user": d[EMH_USE_COL] == 1, "emh_non_user": d[EMH_USE_COL] == 0},
        predictors,
    )
    desc = add_level_rates(desc, d, "n_emh_user", "n_emh_non_user")
    contingency, fisher = unadjusted_tests(d, [EMH_USE_COL], predictors)
    models, tests = nested_logits(s, [EMH_USE_COL], specifications, families)
    # EMH-use rate differences for the levels of the covariates significant in (3)
    diffs = significant_level_diffs(
        desc.assign(emh_outcome=EMH_USE_COL), models["3"], DEMOGRAPHIC_VARIABLES
    )
    return {
        "descriptives_by_emh_use": desc.reset_index(),
        "contingency": contingency,
        "fisher": fisher,
        **{f"logreg_model_{name}": table for name, table in models.items()},
        "logreg_tests": tests,
        "significant_level_diffs": diffs,
    }


def mcnemar_test(table):
    """Exact McNemar test of a paired 2 x 2 table.

    Args:
        table: The 2 x 2 table of counts (results.crosstab of the two paired answers).

    Returns:
        (statistic, p): the smaller discordant count and the exact binomial p.
    """
    test = mcnemar(table, exact=True)
    return test.statistic, test.pvalue


def substitutes(d):
    """What EMH users did before chatbots, compared with the other domains they use.

    How often each substitute was ticked, an exact McNemar test for each pair of
    substitutes, and a paired exact McNemar test of each user's EMH answer against their
    answer for each other domain they use (one test per domain and option). Each family is
    BH-adjusted. The frequencies and pairwise tests use EMH users only. Only valid
    substitution answers count (sub_* is NaN where the answer is blank or ticks "did not
    do this before" with another substitute): an EMH user with an invalid EMH answer is
    left out, and a paired test uses the users with valid answers for both domains.

    Args:
        d: The recoded core sample.

    Returns:
        {file name: table}: frequency (count and % per option), mcnemar (one row per pair
        of options), pairwise_diffs (the pairs as an upper triangle) and
        paired_emh_vs_other (one row per domain and option).
    """
    # What EMH users did before AI (select-all); columns sub_<option key>_<domain key>
    emh_df = d[d[EMH_USE_COL] == 1]
    emh_cols = [f"sub_{key}_{EMH_DOMAIN}" for key in SUBSTITUTE_KEYS.values()]
    options = [SUBSTITUTES_LABELS[number] for number in SUBSTITUTE_KEYS]
    S = emh_df[emh_cols].dropna().set_axis(options, axis=1).astype(int)

    # Substitute frequency, over the EMH users with a valid answer (the shared rule,
    # utils/recode.py: a blank answer, or one failing a quality check, is counted in
    # n_missing); the tests below use the same answers
    freq = S.sum().to_frame("count")
    freq["pct"] = (100 * freq["count"] / len(S)).round(1)
    freq["n"] = len(S)
    freq["n_missing"] = len(emh_df) - len(S)
    freq = freq.sort_values(by="count", ascending=False).rename_axis("option")

    # Pairwise exact McNemar, each pair of substitutes
    rows = []
    for a, b in combinations(options, 2):
        table = crosstab(S[a], S[b])
        statistic, p = mcnemar_test(table)
        rows.append(
            {
                "option_a": a,
                "option_b": b,
                "a_pct": S[a].mean() * 100,
                "b_pct": S[b].mean() * 100,
                "a_only": table.loc[1, 0],
                "b_only": table.loc[0, 1],
                "statistic": statistic,
                "p": p,
                "n": len(S),
            }
        )
    mcnemar_table = add_q(pd.DataFrame(rows))

    # The pairs as an upper triangle: options by frequency, each row option against every
    # less frequent one, as row minus column
    tests = {}
    for r in mcnemar_table.itertuples(index=False):
        tests[(r.option_a, r.option_b)] = (r.a_pct, r.b_pct, r.q)
        tests[(r.option_b, r.option_a)] = (r.b_pct, r.a_pct, r.q)
    by_freq = list(freq.index)
    rows = []
    for i, row_option in enumerate(by_freq[:-1]):
        for col_option in by_freq[i + 1 :]:
            row_pct, col_pct, q = tests[(row_option, col_option)]
            rows.append(
                {
                    "row_option": row_option,
                    "col_option": col_option,
                    "row_n": int(freq.loc[row_option, "count"]),
                    "row_pct": row_pct,
                    "col_pct": col_pct,
                    "diff_pp": row_pct - col_pct,
                    "q": q,
                }
            )
    pairwise = pd.DataFrame(rows)

    # Substitutes in every used domain (respondent x domain x option)
    long = pd.concat(
        [
            d[f"sub_{key}_{domain}"]
            .dropna()
            .rename("y")
            .rename_axis("respondent")
            .reset_index()
            .assign(domain=domain, option=SUBSTITUTES_LABELS[number])
            for domain in DOMAIN_KEYS.values()
            for number, key in SUBSTITUTE_KEYS.items()
        ],
        ignore_index=True,
    )
    long["is_emh"] = (long["domain"] == EMH_DOMAIN).astype(int)

    # Paired exact McNemar: each EMH user's EMH answer vs their answer for each other
    # domain they use, one test per domain and option
    emh_y = long[long["is_emh"] == 1].pivot(
        index="respondent", columns="option", values="y"
    )
    other_long = long[long["is_emh"] == 0]
    rows = []
    for domain in other_long["domain"].unique():
        for option in options:
            other = other_long[
                (other_long["domain"] == domain) & (other_long["option"] == option)
            ].set_index("respondent")["y"]
            ids = emh_y.index.intersection(other.index)
            if ids.empty:
                continue
            emh = emh_y.loc[ids, option].astype(int)
            other = other.loc[ids].astype(int)
            table = crosstab(emh, other)
            statistic, p = mcnemar_test(table)
            rows.append(
                {
                    "domain": domain,
                    "option": option,
                    "n": len(ids),
                    "emh_pct": emh.mean() * 100,
                    "other_pct": other.mean() * 100,
                    "emh_only": table.loc[1, 0],
                    "other_only": table.loc[0, 1],
                    "statistic": statistic,
                    "p": p,
                }
            )
    paired = add_q(pd.DataFrame(rows))
    paired["diff_pp"] = paired["emh_pct"] - paired["other_pct"]
    return {
        "frequency": freq.reset_index(),
        "mcnemar": mcnemar_table,
        "pairwise_diffs": pairwise,
        "paired_emh_vs_other": paired,
    }


def benefit_harm_predictors(d, s):
    """Who reports each EMH benefit and harm.

    Predictor descriptives for those who did and did not report each outcome, with level
    rates and differences (add_level_rates); an unadjusted test of each predictor against
    each outcome, BH across all outcomes and predictors, with each level's Fisher's exact
    test at nominal p (both on the core sample, among respondents whose effects answer is
    valid); and logistic regressions of each outcome on the nested specifications of
    composite_index without the EMH category (nested_specifications), EMH use in all
    three: (1) demographics, chatbot and EMH use, (2) + usage, (3) + the other household
    activity categories. One joint Wald test per covariate in (3) (the categories one
    block), BH within the user features (demographics, chatbot) and within the usage
    features (EMH use, usage, categories), each pooling the outcomes; the likelihood ratio
    tests of (2) vs (1) and (3) vs (2) are one more family (nested_logits; regression
    sample).

    Args:
        d: The recoded core sample (descriptives, unadjusted tests).
        s: The recoded regression sample (logistic regressions).

    Returns:
        {file name: table}: descriptives_by_outcome, contingency, fisher,
        logreg_model_1/2/3, logreg_tests and significant_level_diffs.
    """
    specifications = nested_specifications(
        DEMOGRAPHIC_VARIABLES + CHATBOT + [EMH_USE_COL]
    )
    families = {
        "User features": DEMOGRAPHIC_VARIABLES + CHATBOT,
        "Usage features": [EMH_USE_COL] + USAGE_VARIABLES + [CATEGORIES],
    }
    # The covariates of (3)
    predictors = (
        DEMOGRAPHIC_VARIABLES
        + CHATBOT
        + [EMH_USE_COL]
        + USAGE_VARIABLES
        + NON_EMH_DOMAINS
    )
    parts = []
    for col in EMH_COLS:
        valid = d[col].notna()  # the effects answer is valid
        part = group_descriptives(
            d,
            {"reported": d[col] == 1, "not_reported": valid & (d[col] != 1)},
            predictors,
        )
        part.insert(0, "outcome", col)
        parts.append(part)
    desc = (
        pd.concat(parts)
        .reset_index()
        .set_index(["outcome", "variable", "type", "level"])
    )
    desc = add_level_rates(desc, d, "n_reported", "n_not_reported", by="outcome")
    contingency, fisher = unadjusted_tests(d, EMH_COLS, predictors)
    models, tests = nested_logits(s, EMH_COLS, specifications, families)
    # Outcome rate differences for the levels of the covariates significant in (3)
    diffs = significant_level_diffs(
        desc.rename_axis(index={"outcome": "emh_outcome"}),
        models["3"],
        DEMOGRAPHIC_VARIABLES,
    )
    return {
        "descriptives_by_outcome": desc.reset_index(),
        "contingency": contingency,
        "fisher": fisher,
        **{f"logreg_model_{name}": table for name, table in models.items()},
        "logreg_tests": tests,
        "significant_level_diffs": diffs,
    }


def benefit_harm_coupling(d, s):
    """How often each EMH benefit and harm is reported, and how they co-occur.

    Frequencies over the core sample's valid answers to each effects question (an answer
    failing a quality check counted in n_missing), and the same within the EMH users;
    co-occurrence and the combinations of any benefit and any harm (both also within the
    EMH users), and Fisher's exact test and phi for each benefit x harm pair, BH across all
    pairs, among the core-sample respondents whose positive and negative effects answers
    are both valid. Logistic
    regression of each harm on all the benefits, unadjusted and adjusted for the number of
    non-EMH effects, with one joint Wald test per covariate (each benefit is a single 0/1
    term), BH across harms and benefits within each model set, the adjustment for the number
    of non-EMH effects not corrected (regression sample).

    Args:
        d: The recoded core sample (descriptives, Fisher tests).
        s: The recoded regression sample (logistic regressions).

    Returns:
        {file name: table}: frequency, frequency_emh_users, cooccurrence,
        cooccurrence_emh_users, combination, combination_emh_users, flows, fisher and, for
        each adjustment set (none, n_nonemh_effects), logreg_added_adj_<set> (one row per
        harm and term) and logreg_joint_adj_<set> (one row per harm and covariate).
    """
    # Each benefit and harm, over its question's valid answers: the core sample, and the
    # EMH users in it
    freq = effect_frequency(d)
    freq_emh = effect_frequency(d[d[EMH_USE_COL] == 1])

    # The joint tables and the tests pair a benefit with a harm: both answers valid
    d = d.dropna(subset=EMH_COLS)
    B, H = d[EMH_BENEFIT_COLS], d[EMH_HARM_COLS]

    # Each benefit x harm pair: the core sample, and the EMH users in it
    cooccurrence = effect_cooccurrence(d)
    cooccurrence_emh = effect_cooccurrence(d[d[EMH_USE_COL] == 1])

    # Mutually exclusive combinations of any benefit and any harm: the core sample, and the
    # EMH users in it
    combination = effect_combination(d)
    combination_emh = effect_combination(d[d[EMH_USE_COL] == 1])

    # Respondents with each benefit (or none) and each harm (or none); select-all items,
    # so one respondent can count in several flows
    any_b, any_h = B.astype(bool).any(axis=1), H.astype(bool).any(axis=1)
    sources = {col: B[col].astype(bool) for col in EMH_BENEFIT_COLS} | {
        "no_benefit": ~any_b
    }
    targets = {col: H[col].astype(bool) for col in EMH_HARM_COLS} | {"no_harm": ~any_h}
    flows = pd.DataFrame(
        [
            {"source": source, "target": target, "count": int((s_mask & t_mask).sum())}
            for source, s_mask in sources.items()
            for target, t_mask in targets.items()
        ]
    )

    # Fisher's exact test of each benefit x harm pair (unadjusted)
    rows = []
    for b in EMH_BENEFIT_COLS:
        for h in EMH_HARM_COLS:
            test = level_tests(d, h, [b]).iloc[0]
            rows.append(
                {
                    "harm": h,
                    "benefit": b,
                    "estimate": test["estimate"],
                    "phi": np.corrcoef(B[b].astype(bool), H[h].astype(bool))[0, 1],
                    "p": test["p"],
                }
            )
    fisher = add_q(pd.DataFrame(rows)).sort_values(by="harm")

    # Logistic regression of each harm on the benefits, unadjusted and adjusted for the
    # number of non-EMH effects
    n_emh_effects = s[EMH_BENEFIT_COLS].sum(axis=1, skipna=False) + s[
        EMH_HARM_COLS
    ].sum(axis=1, skipna=False)
    logits = logits_by_adjustment(
        s.assign(n_nonemh_effects=s["n_benefits"] + s["n_harms"] - n_emh_effects),
        EMH_HARM_COLS,
        EMH_BENEFIT_COLS,
        {"none": [], "n_nonemh_effects": ["n_nonemh_effects"]},
        "harm",
    )
    return {
        "frequency": freq.reset_index(),
        "frequency_emh_users": freq_emh.reset_index(),
        "cooccurrence": cooccurrence.reset_index(),
        "cooccurrence_emh_users": cooccurrence_emh.reset_index(),
        "combination": combination.reset_index(),
        "combination_emh_users": combination_emh.reset_index(),
        "flows": flows,
        "fisher": fisher,
        **{f"logreg_added_adj_{name}": terms for name, (terms, _) in logits.items()},
        **{f"logreg_joint_adj_{name}": joint for name, (_, joint) in logits.items()},
    }


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/mental_health/numbers_mental_health.csv; aibenefits/report/latex_macros/mental_health.py
# formats them as LaTeX macros. Nothing else in this file reads them.
def quoted_numbers(d, s, analyses):
    """The numbers the text quotes that are not a cell of a results CSV.

    Descriptive statistics are on the core sample d, each over the valid answers to the
    questions involved (the shared rule, utils/recode.py); the count of EMH users in the
    regression sample s is the size of the models' EMH group.

    Args:
        d: The recoded core sample.
        s: The recoded regression sample.
        analyses: {analysis: {file name: table}}, the tables main() writes.

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    emh = d[d[EMH_USE_COL] == 1]

    # --- EMH users versus non-EMH users
    rows.append(("emh_users_n", int(emh.shape[0]), "EMH users, core sample"))
    rows.append(
        (
            "emh_users_pct",
            100 * d[EMH_USE_COL].mean(),
            "EMH users, share of the core sample (%)",
        )
    )
    rows.append(
        (
            "emh_users_regression_n",
            int((s[EMH_USE_COL] == 1).sum()),
            "EMH users, regression sample",
        )
    )

    # --- EMH substitution patterns: the new-activity option, EMH vs each other category
    new = analyses["substitutes"]["paired_emh_vs_other"]
    new_activity = next(
        number for number, key in SUBSTITUTE_KEYS.items() if key == "new_activity"
    )
    new = new[new["option"] == SUBSTITUTES_LABELS[new_activity]]
    rows.append(
        (
            "new_activity_more_often_n",
            int((new["diff_pp"] > 0).sum()),
            "other categories for which EMH users more often call EMH a new activity",
        )
    )
    rows.append(("new_activity_categories_n", len(new), "other categories compared"))
    rows.append(
        (
            "new_activity_significant_n",
            int((new["q"] < 0.05).sum()),
            "of those differences, q < 0.05",
        )
    )

    # --- Co-occurrence: any EMH benefit and any EMH negative effect, all respondents (and the
    # EMH users among them) with valid answers to both effects questions
    for prefix, table, who in [
        ("", "combination", ""),
        ("emh_users_valid_both_", "combination_emh_users", "EMH users with "),
    ]:
        combination = analyses["benefit_harm_coupling"][table].set_index("combination")
        for name, parts, label in [
            ("any_benefit", ["benefit_only", "both"], "at least one EMH benefit"),
            ("any_harm", ["both", "harm_only"], "at least one EMH negative effect"),
        ]:
            rows.append(
                (
                    f"{prefix}{name}_n",
                    int(combination.loc[parts, "count"].sum()),
                    f"{who}{label}, valid answers to both questions",
                )
            )
            rows.append(
                (
                    f"{prefix}{name}_pct",
                    100 * combination.loc[parts, "share"].sum(),
                    f"{who}{label} (%)",
                )
            )

    # --- EMH users' benefits and negative effects (core sample, valid answers)
    benefits, harms = emh[EMH_BENEFIT_COLS].dropna(), emh[EMH_HARM_COLS].dropna()
    both = emh[EMH_COLS].dropna()
    any_benefit, any_harm = (
        both[EMH_BENEFIT_COLS].any(axis=1),
        both[EMH_HARM_COLS].any(axis=1),
    )
    rows.append(
        (
            "emh_users_any_benefit_pct",
            100 * benefits.any(axis=1).mean(),
            "EMH users reporting at least one EMH benefit (%), valid positive-effects answers",
        )
    )
    rows.append(
        (
            "emh_users_any_harm_pct",
            100 * harms.any(axis=1).mean(),
            "EMH users reporting at least one EMH negative effect (%), valid negative-effects answers",
        )
    )
    rows.append(
        (
            "emh_users_both_pct",
            100 * (any_benefit & any_harm).mean(),
            "EMH users reporting at least one of each (%), valid answers to both questions",
        )
    )
    rows.append(
        (
            "emh_users_less_isolated_and_dependent_pct",
            100
            * (
                (both["benefit_less_isolated"] == 1) & (both["harm_dependent"] == 1)
            ).mean(),
            "EMH users reporting feeling less isolated and emotionally dependent (%), valid answers to both",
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
        description="Run the mental health analyses and write their result CSVs."
    )
    p.add_argument(
        "--descriptive-sample",
        type=Path,
        default=PROCESSED / "core_sample.csv",
        help="sample of the descriptive statistics (default: %(default)s)",
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=PROCESSED / "regression_sample.csv",
        help="sample of the models (default: %(default)s)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS,
        help="outputs folder; results/mental_health/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Run the four analyses and write their result CSVs.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "mental_health"
    d = recode(
        pd.read_csv(
            args.descriptive_sample, low_memory=False, float_precision="round_trip"
        )
    )
    s = recode(pd.read_csv(args.sample, low_memory=False, float_precision="round_trip"))
    analyses = {
        "emh_predictors": emh_predictors(d, s),
        "substitutes": substitutes(d),
        "benefit_harm_predictors": benefit_harm_predictors(d, s),
        "benefit_harm_coupling": benefit_harm_coupling(d, s),
    }

    for analysis, tables in analyses.items():
        (results / analysis).mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(results / analysis / f"{name}.csv", index=False)

    numbers = quoted_numbers(d, s, analyses)
    numbers.to_csv(results / "numbers_mental_health.csv", index=False)

    for analysis, tables in analyses.items():
        print(f"{analysis}: {', '.join(tables)}")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
