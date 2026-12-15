"""The benefits index: who benefits, what AI substitutes for, and how usage intensity relates to benefits.

Inputs, in data/processed/nov_2026/, built by aibenefits/sample/build_samples.py
(not committed); one row per respondent, answers as text, and the index:

    --descriptive-sample  core_sample.csv: the 1,853 current chatbot users. The
                          descriptive statistics follow the shared rule (utils/recode.py):
                          shares, means, distributions, Gini coefficients and the paired
                          comparisons are over the valid answers (a blank answer, or one
                          failing a quality check, is set aside): the index where it is
                          defined (1,757), the 6,251 respondent-category pairs in use
                          with a valid substitution answer, usefulness where rated, and
                          the power users where the answers behind the flag are given.
                          The summary statistics table uses it (index defined).
    --sample              regression_sample.csv: 1,853 -> 1,719 (quality checks) -> 1,707
                          (covariate check). Every model (and number from one) uses it.

The index:

    B = 1/2 (P + U) - N                                         column cbi
    P = share of the 8 positive effects ticked                  b1 / 8 (column b1 counts them)
    U = average usefulness (0 to 4) across the categories used,  b2 / 4 (column b2, 0 to 4)
        divided by 4
    N = share of the 11 negative effects ticked                 h / 11 (column h counts them)

The robustness checks on the index are in run_index_weights.py, and the comparison with
GDP-B in run_gdpb_validation.py.

Output (--out-dir, default outputs/), in its results/composite_index/ (results/ below). The
numbers behind each table and figure are CSVs in results/, from which
aibenefits/report/latex_tables/composite_index.py writes the tables
(outputs/latex_tables/composite_index/) and aibenefits/report/figures/composite_index.py draws
the figures (outputs/figures/). The numbers the text quotes are cells of these CSVs
or rows of numbers_cbi.csv (the quoted_numbers section), which
aibenefits/report/latex_macros/composite_index.py writes as LaTeX macros.

    Who benefits?
        results/summary_statistics.csv              summary statistics of the index (tab_summary_statistics)
        results/main_specification_coefficients.csv the index on user and usage features: coefficients,
        results/main_specification_fit.csv          and N, R^2 and Shapley shares (tab_main_specification)
        results/main_specification_wald_tests.csv   Wald tests with Benjamini-Hochberg q-values, nested F-tests

    Chatbot use substitutes for other user behaviors
        results/what_ai_replaces.csv                what AI replaces, by category (fig10_what_ai_replaces)
        results/professional_or_paid.csv            AI replaced a professional or a paid product, in at least
                                                    one category and by category (fig00_headline, panel B)
        results/usefulness_new_vs_substituted.csv   usefulness of new vs substituted activities
        results/usefulness_within_respondent.csv    the same, within respondent (both: fig11_new_vs_substituted)
        results/benefits_by_breadth.csv             benefits by what AI replaced and number of categories
        results/benefits_gap_by_alternative.csv     benefits gap by alternative (both: fig12_benefits_by_replacement)
        results/new_activity_coefficients.csv       the index on having a new activity: coefficients,
        results/new_activity_fit.csv                and N, R^2 and respondents with one (tab_new_activity)
        results/substitution_regressions_coefficients.csv  the index on the shares of domains in which
        results/substitution_regressions_fit.csv           AI replaced each alternative (tab_substitution_regressions)
        (what_ai_replaces.csv is also tab_what_ai_replaces)

    Relating usage intensity to benefits
        results/power_users_gini.csv                Gini coefficients and power users' shares
        results/power_users_concentration_curves.csv  concentration curves (both: fig13_power_users_gini)
        results/intensive_extensive_margins_coefficients.csv  weekly time (intensive) vs categories
        results/intensive_extensive_margins_fit.csv           (extensive): coefficients, N and R^2,
        results/intensive_extensive_margins_tests.csv         Wald tests with BH q-values, one family
                                                              (tab_intensive_extensive_margins)

    Numbers quoted in the text
        results/numbers_cbi.csv                     shares, correlations, Gini coefficients, rescaled
                                                    coefficients, counts, ranges and the test of the
                                                    50 weekly-time-group x category interactions

Power users have used chatbots for a year or more, use one at least a few times a week,
and use the most-used chatbot frequently for work.

Regressions are OLS with HC3 robust standard errors and t-based p-values and intervals
(the shared rule, utils/stats.py), with the outcome standardized (mean 0, SD 1), so
coefficients are in standard deviations; intervals are 95%. The Wald tests use the HC3
covariance; the nested F-tests between columns are classical (not robust).

Run it from the repo root with:

    uv run python -m aibenefits.analysis.composite_index.run_cbi [--descriptive-sample PATH] [--sample PATH] [--out-dir FOLDER]
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aibenefits.analysis.composite_index.data import (
    DOMAIN_BLOCK,
    SHAPLEY_GROUPS,
    SUBSTITUTE_LABELS,
    WEEKLY_TIME_LABELS,
    recode,
)
from aibenefits.analysis.utils.recode import (
    CHATBOT_FIXED_EFFECTS,
    DEMOGRAPHICS,
    DOMAIN_INDICATORS,
    DOMAIN_KEYS,
    DOMAIN_LABELS,
    MAIN_SPECIFICATION,
    SUBSTITUTE_KEYS,
    USAGE,
    add_columns,
    is_option,
    option_number,
    sentiment,
    validity,
)
from aibenefits.analysis.utils.results import (
    model_tables,
    numbers_table,
    share_row,
)
from aibenefits.analysis.utils.stats import (
    add_q,
    blocks_of,
    design,
    fit_model,
    fit_nested,
    r_squared,
    shapley_owen,
    standardize,
    wald_joint,
    wald_linear,
)
from aibenefits.config import OUTPUTS, PROCESSED
from aibenefits.sample.codebook import DOMAINS

# Each domain's codebook stem (PERSONAL_<stem>_*), by domain key
DOMAIN_STEMS = {key: DOMAINS[number - 1] for number, key in DOMAIN_KEYS.items()}
# Groups of regressors (DEMOGRAPHICS, CHATBOT_FIXED_EFFECTS, USAGE and DOMAIN_INDICATORS
# come from utils/recode.py)
WEEKLY_TIME = [f"time_{group}" for group in range(1, 6)]
TIME_X_DOMAINS = [f"time_x_{key}" for key in DOMAIN_KEYS.values()]
CONTROLS = DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS
# The main-specification table's columns (nested)
MAIN_SPECIFICATIONS = {
    "1": CONTROLS,
    "2": CONTROLS + USAGE,
    "3": MAIN_SPECIFICATION,
}
# The intensive and extensive margins table's columns (nested): weekly time, plus the ten
# domain indicators, plus each domain interacted with the weekly-time score
MARGIN_SPECIFICATIONS = {
    "1": WEEKLY_TIME + CONTROLS,
    "2": WEEKLY_TIME + DOMAIN_INDICATORS + CONTROLS,
    "3": WEEKLY_TIME + DOMAIN_INDICATORS + TIME_X_DOMAINS + CONTROLS,
}
# Share of the respondent's domains in which AI replaced each substitute
SHARES = [f"share_{name}" for name in SUBSTITUTE_LABELS]
# The new-activity table's columns (nested): having at least one new activity, with the
# main specification's three sets of controls
NEW_ACTIVITY_SPECIFICATIONS = {
    "1": ["has_new_activity"] + CONTROLS,
    "2": ["has_new_activity"] + CONTROLS + USAGE,
    "3": ["has_new_activity"] + CONTROLS + USAGE + DOMAIN_INDICATORS,
}
# The substitution regressions table's columns (not nested): the share of domains in which AI
# replaced a market input, then each substitute's share. The domain indicators add up to the
# number of domains, so it drops out of column 4.
SUBSTITUTION_SPECIFICATIONS = {
    "1": ["share_market"] + CONTROLS,
    "2": ["share_market", "n_domains"] + CONTROLS + USAGE,
    "3": SHARES + ["n_domains"] + CONTROLS + USAGE,
    "4": SHARES + CONTROLS + USAGE + DOMAIN_INDICATORS,
}
# The test that the ten category coefficients are equal: nine differences of neighbors
EQUAL_CATEGORIES = [
    {DOMAIN_INDICATORS[i]: 1.0, DOMAIN_INDICATORS[i + 1]: -1.0}
    for i in range(len(DOMAIN_INDICATORS) - 1)
]
# The average category coefficient
AVERAGE_CATEGORY = {name: 1 / len(DOMAIN_INDICATORS) for name in DOMAIN_INDICATORS}


# Wald tests on the main specification (column 3), one family each for user features
# and usage features: (test name, regressors tested jointly)
USER_FEATURE_TESTS = [
    (name, blocks_of(CONTROLS)[variable])
    for name, variable in [
        ("Age", "age"),
        ("Gender", "gender"),
        ("Income", "income"),
        ("Education", "education"),
        ("Race", "race"),
        ("Hispanic", "hispanic"),
        ("Party", "party"),
        ("Language", "other_language"),
        ("Chatbot", "chatbot"),
    ]
]
USAGE_FEATURE_TESTS = [
    (name, blocks_of(USAGE)[variable])
    for name, variable in [
        ("Frequency", "frequency"),
        ("NumberOfChatbots", "n_chatbots"),
        ("WorkUse", "work_use"),
        ("Paid", "paid"),
    ]
] + [("Categories", DOMAIN_INDICATORS)]
# One more positive effect raises the index by 1/2 * 1/8
ONE_POSITIVE_EFFECT = 1 / 16
# Number of domains used, with 5 or more grouped together
BREADTH_GROUPS = [1, 2, 3, 4, 5]
BREADTH_LABELS = ["1", "2", "3", "4", "5+"]


# ---------------------------------------------------------------- variables
def market_replaced(data, key):
    """Whether AI replaced a professional or a paid product in a domain.

    Args:
        data: A prepared sample, or prepare_variables()'s columns.
        key: The domain's key.

    Returns:
        A boolean Series (False where the domain is not used or its answer is not valid).
    """
    return (data[f"replaced_professional_{key}"] == 1) | (
        data[f"replaced_paid_product_{key}"] == 1
    )


def prepare_variables(df):
    """Add the variables of this analysis to the recoded sample.

    Called separately on the core sample and on the regression sample: the centered
    weekly time and its interactions are centered within the sample given.

    Args:
        df: A recoded sample (data.recode).

    Returns:
        A copy of df with the index's parts on a 0-1 scale; for each domain, whether its
        substitution answer is valid (valid_<domain>), what AI replaced
        (replaced_<substitute>_<domain>: 0 if the domain is not used, NaN if it is used
        but the answer is not valid), whether it was compared with that and found more
        useful; the number of domains with a valid substitution answer (n_valid_domains),
        the share of them in which AI replaced each substitute (share_<substitute>) and a
        market input (share_market), and whether any is a new activity (has_new_activity);
        usage frequency and weekly time as ranks and bands; and the power-user flags.
    """
    out = {}

    # The parts on a 0-1 scale: P, U and N
    out["positive_effects"] = df["b1"] / 8
    out["usefulness"] = df["b2"] / 4
    out["harms"] = df["h"] / 11
    out["benefits"] = 0.5 * (out["positive_effects"] + out["usefulness"])

    # Per domain: what did AI replace, and is AI more useful? sub_<substitute>_<domain>
    # (utils.recode.domain_flags) is NaN where the domain is not used or its answer is not
    # valid (blank, or "did not do this before" ticked with another substitute)
    for key, stem in DOMAIN_STEMS.items():
        used = df[f"use_{key}"]
        out[f"valid_{key}"] = validity(df, f"substitutes_valid_{stem.lower()}").astype(
            float
        )
        for name in SUBSTITUTE_KEYS.values():
            out[f"replaced_{name}_{key}"] = df[f"sub_{name}_{key}"].where(
                used == 1, 0.0
            )
        comparative = f"PERSONAL_{stem}_COMPARATIVE"
        out[f"compared_{key}"] = df[comparative].notna().astype(float) * used
        out[f"more_useful_{key}"] = (
            is_option(df, comparative, [1, 2]) * used
        )  # much/slightly more useful

    # Share of the respondent's domains with a valid substitution answer in which AI
    # replaced each substitute, and a market input (a professional or a paid product); NaN
    # if none is valid
    out["n_valid_domains"] = sum(out[f"valid_{key}"] for key in DOMAIN_KEYS.values())
    for name in SUBSTITUTE_LABELS:
        replaced = sum(
            out[f"replaced_{name}_{key}"].fillna(0.0) for key in DOMAIN_KEYS.values()
        )
        out[f"share_{name}"] = replaced / out["n_valid_domains"]
    market = sum(
        market_replaced(out, key).astype(float) for key in DOMAIN_KEYS.values()
    )
    out["share_market"] = market / out["n_valid_domains"]
    # At least one new activity: a domain the respondent did not do before chatbots
    out["has_new_activity"] = (
        (out["share_new_activity"] > 0).astype(float).where(out["n_valid_domains"] > 0)
    )

    # Usage frequency, 0 = less than once a month ... 5 = multiple times a day
    out["frequency_rank"] = 6 - option_number(df, "USE_FREQUENCY")
    # Weekly time in six bands, 0 = less than 15 minutes ... 5 = 5 hours or more
    weekly_time = (option_number(df, "USE_TIME_WEEK") - 1).clip(upper=5)
    out["time_band"] = weekly_time
    for group in range(1, 6):
        out[f"time_{group}"] = (
            (weekly_time == group).astype(float).where(weekly_time.notna())
        )

    # Weekly time as a score (0-5) interacted with each domain, both centered, so that in the
    # interacted model the time coefficients are at the average domain mix and the domain
    # coefficients at the average weekly time
    out["time_score_centered"] = weekly_time - weekly_time.mean()
    for key in DOMAIN_KEYS.values():
        uses = df[f"use_{key}"]
        out[f"time_x_{key}"] = out["time_score_centered"] * (uses - uses.mean())

    # Power users (concentration figure): has used chatbots for a year or more, uses one at least a
    # few times a week, and uses the most-used chatbot frequently for work
    out["long_tenure"] = is_option(
        df, "USE_DURATION", [4, 5]
    )  # 1-2 years, more than 2 years
    out["frequent_use"] = is_option(
        df, "USE_FREQUENCY", [1, 2, 3]
    )  # a few times a week or more
    out["frequent_work_use"] = is_option(
        df, "WORK_USE_MOST_USED", [1]
    )  # yes, frequently
    out["power_user_by_usage"] = (
        out["long_tenure"] * out["frequent_use"] * out["frequent_work_use"]
    )
    return add_columns(df, out)


def index_defined(data):
    """The respondents whose index is defined.

    Args:
        data: A prepared sample.

    Returns:
        The rows with valid effects answers and at least one domain rated (all of the
        regression sample).
    """
    return data[data["cbi"].notna()]


# ---------------------------------------------------------------- who benefits
def summary_statistics(data):
    """Percentiles, mean, SD and N of the index and its parts (tab_summary_statistics).

    Each is winsorized at its 1st and 99th percentiles.

    Args:
        data: The core sample, index defined (index_defined()).

    Returns:
        A DataFrame: variable, p01, p25, p50, p75, p99, mean, sd and n.
    """
    rows = []
    for column in ["cbi", "b1", "b2", "h"]:
        values = data[column].astype(float)
        values = values.clip(values.quantile(0.01), values.quantile(0.99))
        percentiles = {
            f"p{round(100 * q):02d}": values.quantile(q)
            for q in (0.01, 0.25, 0.50, 0.75, 0.99)
        }
        rows.append(
            {
                "variable": column,
                **percentiles,
                "mean": values.mean(),
                "sd": values.std(ddof=1),
                "n": int(values.count()),
            }
        )
    return pd.DataFrame(rows)


def main_specification(data):
    """The main-specification table: three nested models and the Shapley-Owen split of each R^2.

    Args:
        data: The regression sample.

    Returns:
        ({column: fit}, {column: {block: share of R^2}}), columns "1" to "3"; each column's
        Shapley blocks are those it adds (SHAPLEY_GROUPS, in order).
    """
    y = standardize(data["cbi"])
    fits = {
        name: fit
        for name, (fit, _) in fit_nested("ols", y, data, MAIN_SPECIFICATIONS).items()
    }
    r2 = partial(r_squared, y, data)
    blocks = list(SHAPLEY_GROUPS)
    shapley = {
        name: shapley_owen({g: SHAPLEY_GROUPS[g] for g in blocks[:n]}, r2)
        for name, n in zip(MAIN_SPECIFICATIONS, (2, 3, 4))
    }
    return fits, shapley


def nested_f_test(small, big):
    """Classical F-test that the regressors in `big` but not in `small` add nothing.

    Args:
        small: An OLS fit.
        big: An OLS fit with small's regressors and more, on the same rows.

    Returns:
        (statistic, numerator df, denominator df, p).
    """
    added = len(big.params) - len(small.params)
    statistic = ((big.rsquared - small.rsquared) / added) / (
        (1 - big.rsquared) / big.df_resid
    )
    return statistic, added, big.df_resid, stats.f.sf(statistic, added, big.df_resid)


def wald_tests(fits):
    """The Wald tests on the main specification (column 3) and the nested F-tests between columns.

    Args:
        fits: main_specification()'s fits.

    Returns:
        A DataFrame: family (user features, usage features, nested F-tests), test,
        statistic, df, df_residual (F-tests), p and q (BH within each family).
    """
    rows = []
    for family, tests in [
        ("User features", USER_FEATURE_TESTS),
        ("Usage features", USAGE_FEATURE_TESTS),
    ]:
        for name, regressors in tests:
            statistic, df, p = wald_joint(fits["3"], regressors)
            rows.append(
                {
                    "family": family,
                    "test": name,
                    "statistic": statistic,
                    "df": df,
                    "df_residual": np.nan,
                    "p": p,
                }
            )
    for name, small, big in [
        ("UsageCharacteristics", "1", "2"),
        ("Categories", "2", "3"),
    ]:
        statistic, df, df_residual, p = nested_f_test(fits[small], fits[big])
        rows.append(
            {
                "family": "Nested F-tests",
                "test": name,
                "statistic": statistic,
                "df": df,
                "df_residual": df_residual,
                "p": p,
            }
        )
    return add_q(pd.DataFrame(rows), by="family")


# ---------------------------------------------------------------- substitution
def what_ai_replaced_by_domain(data):
    """Share of each domain's users (%) for each alternative, and AI more useful.

    n is the domain's users with a valid substitution answer, the denominator of the shares
    (the shared rule, utils/recode.py: an answer failing a quality check leaves it and is
    counted in n_missing); n_compared, those who compared AI with what it replaced (the
    denominator of more_useful). The comparison is with what the substitution answer says
    AI replaced, so it is used only where that answer is valid.

    Args:
        data: The prepared core sample.

    Returns:
        A DataFrame (fig10_what_ai_replaces): domain, n, n_missing, one share per
        alternative, n_compared and more_useful; the last row is all domains.
    """
    rows = []
    totals = {name: 0.0 for name in SUBSTITUTE_LABELS}
    total_valid = total_missing = 0
    for key, label in DOMAIN_LABELS.items():
        users = data[data[f"use_{key}"] == 1]
        valid = users[users[f"valid_{key}"] == 1]
        compared = valid[valid[f"compared_{key}"] == 1]
        row = {"domain": label, "n": len(valid), "n_missing": len(users) - len(valid)}
        for name in SUBSTITUTE_LABELS:
            row[name] = 100 * valid[f"replaced_{name}_{key}"].sum() / len(valid)
            totals[name] += valid[f"replaced_{name}_{key}"].sum()
        row["n_compared"] = len(compared)
        row["more_useful"] = 100 * compared[f"more_useful_{key}"].mean()
        rows.append(row)
        total_valid += len(valid)
        total_missing += row["n_missing"]

    all_domains = {
        "domain": "All domains",
        "n": total_valid,
        "n_missing": total_missing,
    }
    for name in SUBSTITUTE_LABELS:
        all_domains[name] = 100 * totals[name] / total_valid
    compared_total = sum(
        (data[f"compared_{key}"] * data[f"valid_{key}"]).sum()
        for key in DOMAIN_KEYS.values()
    )
    more_useful_total = sum(
        (data[f"more_useful_{key}"] * data[f"valid_{key}"]).sum()
        for key in DOMAIN_KEYS.values()
    )
    all_domains["n_compared"] = int(compared_total)
    all_domains["more_useful"] = 100 * more_useful_total / compared_total
    rows.append(all_domains)
    return pd.DataFrame(rows)


def respondent_domain_pairs(data):
    """The respondent-domain pairs in use with a valid substitution answer.

    Args:
        data: The prepared core sample.

    Returns:
        A DataFrame, one row per pair: respondent (data's index), domain, usefulness (0-4,
        NaN if not rated) and new (whether the activity is new).
    """
    rows = []
    for key, label in DOMAIN_LABELS.items():
        for respondent in data.index[data[f"valid_{key}"] == 1]:
            rows.append(
                {
                    "respondent": respondent,
                    "domain": label,
                    "usefulness": data.at[respondent, f"useful_{key}"],
                    "new": data.at[respondent, f"replaced_new_activity_{key}"],
                }
            )
    return pd.DataFrame(rows)


def usefulness_new_vs_substituted(pairs):
    """Mean usefulness in new and substituted activities, by domain and overall (rated pairs).

    Args:
        pairs: respondent_domain_pairs().

    Returns:
        A DataFrame: domain, new, substituted, n_new and n_substituted; the last row is all
        domains.
    """
    pairs = pairs[pairs["usefulness"].notna()]
    rows = []
    groups = [
        (label, pairs[pairs["domain"] == label]) for label in DOMAIN_LABELS.values()
    ] + [("All domains", pairs)]
    for label, subset in groups:
        new = subset[subset["new"] == 1]["usefulness"]
        substituted = subset[subset["new"] == 0]["usefulness"]
        rows.append(
            {
                "domain": label,
                "new": new.mean(),
                "substituted": substituted.mean(),
                "n_new": len(new),
                "n_substituted": len(substituted),
            }
        )
    return pd.DataFrame(rows)


def within_respondent_comparison(pairs):
    """Mean usefulness in new vs substituted domains, within respondents with both (rated pairs).

    Args:
        pairs: respondent_domain_pairs().

    Returns:
        A DataFrame: comparison (lower, same or higher in new), share (%), n_respondents
        and mean_gap (new minus substituted).
    """
    pairs = pairs[pairs["usefulness"].notna()]
    means = pairs.groupby(["respondent", "new"])["usefulness"].mean().unstack().dropna()
    gap = means[1] - means[0]
    return pd.DataFrame(
        {
            "comparison": ["Lower in new", "Same", "Higher in new"],
            "share": [
                100 * (gap < 0).mean(),
                100 * (gap == 0).mean(),
                100 * (gap > 0).mean(),
            ],
            "n_respondents": len(gap),
            "mean_gap": gap.mean(),
        }
    )


def replacement_sample(data):
    """The respondents of the benefits-by-replacement comparisons.

    Args:
        data: The prepared core sample.

    Returns:
        The rows with the index defined and at least one domain with a valid substitution
        answer.
    """
    return data[data["cbi"].notna() & (data["n_valid_domains"] > 0)]


def benefits_by_breadth(data):
    """Mean index (SD) by number of domains, with and without a replaced market input.

    Args:
        data: The prepared core sample.

    Returns:
        A DataFrame: domains, series, mean and n.
    """
    data = replacement_sample(data)
    index = standardize(data["cbi"])
    breadth = data["n_domains"].clip(upper=5)
    market = (data["share_professional"] > 0) | (data["share_paid_product"] > 0)
    rows = []
    for group, label in zip(BREADTH_GROUPS, BREADTH_LABELS):
        for replaced, series in [
            (True, "Replaced a professional or paid product"),
            (False, "Did not"),
        ]:
            subset = index[(breadth == group) & (market == replaced)]
            rows.append(
                {
                    "domains": label,
                    "series": series,
                    "mean": subset.mean(),
                    "n": len(subset),
                }
            )
    return pd.DataFrame(rows)


def benefits_gap_by_alternative(data):
    """The index gap between respondents for whom AI ever replaced an alternative and the rest.

    "Same number of domains" takes this gap within each breadth group and averages it,
    weighting each group by its number of respondents.

    Args:
        data: The prepared core sample.

    Returns:
        A DataFrame: row (the alternative), raw and same_breadth (SD), and n_ever.
    """
    data = replacement_sample(data)
    index = standardize(data["cbi"])
    breadth = data["n_domains"].clip(upper=5)
    rows = []
    for name, label in SUBSTITUTE_LABELS.items():
        ever = data[f"share_{name}"] > 0
        raw = index[ever].mean() - index[~ever].mean()
        gaps, weights = [], []
        for group in BREADTH_GROUPS:
            in_group = breadth == group
            gaps.append(index[in_group & ever].mean() - index[in_group & ~ever].mean())
            weights.append(in_group.sum())
        rows.append(
            {
                "row": label,
                "raw": raw,
                "same_breadth": np.average(gaps, weights=weights),
                "n_ever": int(ever.sum()),
            }
        )
    return pd.DataFrame(rows)


def professional_or_paid(data):
    """Share for whom AI replaced a professional or a paid product, overall and by domain.

    Over the valid substitution answers (the shared rule, utils/recode.py): the summary row
    is over the respondents with a valid answer for at least one domain they use, each
    domain's row over its users with a valid answer.

    Args:
        data: The prepared core sample.

    Returns:
        A DataFrame (fig00_headline, panel B): group ("summary", then "domain" in survey
        order), domain and the share_row columns (k, n, share_pct, lo_pct, hi_pct).
    """
    answered = data[data["n_valid_domains"] > 0]
    any_market = sum(market_replaced(answered, key) for key in DOMAIN_KEYS.values()) > 0
    rows = [
        {
            "group": "summary",
            "domain": "In at least one category",
            **share_row(any_market.sum(), len(answered)),
        }
    ]
    for key, label in DOMAIN_LABELS.items():
        valid = data[data[f"valid_{key}"] == 1]
        rows.append(
            {
                "group": "domain",
                "domain": label,
                **share_row(market_replaced(valid, key).sum(), len(valid)),
            }
        )
    return pd.DataFrame(rows)


def substitution_tables(data):
    """The numbers of the three substitution figures.

    Args:
        data: The prepared core sample.

    Returns:
        {file name: table}: what_ai_replaces (share of each category's users for whom AI
        replaced each alternative, and who say AI is more useful than it),
        usefulness_new_vs_substituted (mean usefulness of AI in new and in substituted
        activities, by category), usefulness_within_respondent (respondents with both: is
        their mean usefulness in new ones lower, the same or higher?), benefits_by_breadth
        (mean index by number of categories used, for respondents for whom AI replaced a
        professional or a paid product, and for everyone else) and
        benefits_gap_by_alternative (for each alternative, the index gap between
        respondents for whom AI replaced it and those for whom it never did), and
        professional_or_paid (AI replaced a professional or a paid product).
    """
    pairs = respondent_domain_pairs(data)
    return {
        "what_ai_replaces": what_ai_replaced_by_domain(data),
        "usefulness_new_vs_substituted": usefulness_new_vs_substituted(pairs),
        "usefulness_within_respondent": within_respondent_comparison(pairs),
        "benefits_by_breadth": benefits_by_breadth(data),
        "benefits_gap_by_alternative": benefits_gap_by_alternative(data),
        "professional_or_paid": professional_or_paid(data),
    }


def new_activity_models(data):
    """The new-activity table's three nested models.

    CBI on having at least one new activity (a domain the respondent did not do before
    chatbots), with the controls of the main specification's columns 1 to 3.

    Args:
        data: The prepared regression sample.

    Returns:
        {column: fit}, columns "1" to "3".
    """
    fits = fit_nested(
        "ols", standardize(data["cbi"]), data, NEW_ACTIVITY_SPECIFICATIONS
    )
    return {name: fit for name, (fit, _) in fits.items()}


def substitution_regression_models(data):
    """The substitution regressions table's four models.

    CBI on the share of the respondent's domains in which AI replaced a market input
    (columns 1 and 2) or each substitute (columns 3 and 4). A coefficient is the difference in
    the index between replacing it in every domain and in none. The columns are not nested,
    so each is fitted on its own; the regression sample has no missing regressor, so they
    share their rows.

    Args:
        data: The prepared regression sample.

    Returns:
        {column: fit}, columns "1" to "4".

    Raises:
        ValueError: If the models do not have the same number of observations.
    """
    y = standardize(data["cbi"])
    fits = {
        name: fit_model("ols", *design(y, data, columns))[0]
        for name, columns in SUBSTITUTION_SPECIFICATIONS.items()
    }
    if len({int(fit.nobs) for fit in fits.values()}) > 1:
        raise ValueError(
            f"substitution regressions on different rows: { {n: int(f.nobs) for n, f in fits.items()} }"
        )
    return fits


# ---------------------------------------------------------------- usage intensity
def intensive_and_extensive_models(data):
    """The intensive and extensive margins table's three nested models.

    CBI on weekly time (1), plus the ten domain indicators (2), plus each domain interacted
    with the weekly-time score (3), both centered. In (3) the domain coefficients are the
    returns at the average weekly time, and the time coefficients at the average domain mix.

    Args:
        data: The prepared regression sample.

    Returns:
        {column: fit}, columns "1" to "3".
    """
    fits = fit_nested("ols", standardize(data["cbi"]), data, MARGIN_SPECIFICATIONS)
    return {name: fit for name, (fit, _) in fits.items()}


def linear_combination(fit, weights):
    """A weighted sum of a fit's coefficients, with its SE, 95% CI and p.

    Args:
        fit: A fitted statsmodels results object.
        weights: {parameter name: weight}.

    Returns:
        A dict: estimate, se, ci_lo, ci_hi and p (t with the fit's residual df when the
        fit uses t, else normal).
    """
    names = list(weights)
    w = np.array([weights[name] for name in names], dtype=float)
    estimate = float(w @ fit.params[names])
    se = float(np.sqrt(w @ fit.cov_params().loc[names, names].to_numpy() @ w))
    distribution = stats.t(fit.df_resid) if fit.use_t else stats.norm
    critical = distribution.ppf(0.975)
    return {
        "estimate": estimate,
        "se": se,
        "ci_lo": estimate - critical * se,
        "ci_hi": estimate + critical * se,
        "p": float(2 * distribution.sf(abs(estimate / se))),
    }


def intensive_extensive_margins(fits, full_interactions):
    """The intensive and extensive margins table's numbers.

    The usage-intensity Wald tests are one Benjamini-Hochberg family: the table's tests in
    every column and the test of all 50 weekly-time group x category interactions
    (full_interactions_test, model "full").

    Args:
        fits: intensive_and_extensive_models().
        full_interactions: full_interactions_test(): (statistic, df, p).

    Returns:
        (coefficients, fit, tests): coefficients with the average category coefficient
        as the term average_category (columns 2 and 3); N and R^2; and the Wald tests
        (test, model, statistic, df, p, q).
    """
    coefficients, fit = model_tables(fits)
    average = [
        {
            "model": name,
            "term": "average_category",
            **linear_combination(fits[name], AVERAGE_CATEGORY),
            "n": int(fits[name].nobs),
        }
        for name in ("2", "3")
    ]
    coefficients = pd.concat([coefficients, pd.DataFrame(average)], ignore_index=True)
    tests = []
    for name, f in fits.items():
        run = {"weekly_time": wald_joint(f, WEEKLY_TIME)}
        if name != "1":
            run["categories"] = wald_joint(f, DOMAIN_INDICATORS)
            run["equal_categories"] = wald_linear(f, EQUAL_CATEGORIES)
        if name == "3":
            run["time_x_categories"] = wald_joint(f, TIME_X_DOMAINS)
        for test, (statistic, df, p) in run.items():
            tests.append(
                {"test": test, "model": name, "statistic": statistic, "df": df, "p": p}
            )
    statistic, df, p = full_interactions
    tests.append(
        {
            "test": "full_interactions",
            "model": "full",
            "statistic": statistic,
            "df": df,
            "p": p,
        }
    )
    return coefficients, fit, add_q(pd.DataFrame(tests))


def full_interactions_test(data):
    """The Wald test that all 50 weekly-time group x category interactions are zero.

    The model is the intensive and extensive margins table's column 2 plus the
    interactions.

    Args:
        data: The prepared regression sample.

    Returns:
        (statistic, df, p).
    """
    interactions = {
        f"time_{group}_x_{name}": data[f"time_{group}"] * data[name]
        for group in range(1, 6)
        for name in DOMAIN_INDICATORS
    }
    data = data.assign(**interactions)
    y, X = design(
        standardize(data["cbi"]),
        data,
        WEEKLY_TIME + DOMAIN_INDICATORS + list(interactions) + CONTROLS,
    )
    fit, _ = fit_model("ols", y, X)
    return wald_joint(fit, list(interactions))


def usage_key(data):
    """The ranking of usage intensity: weekly-time band first, then frequency.

    Args:
        data: A prepared sample.

    Returns:
        A Series, higher for heavier use.
    """
    return data["time_band"] * 10 + data["frequency_rank"]


def gini(values):
    """The Gini coefficient.

    Args:
        values: The values (not all zero).

    Returns:
        The Gini coefficient, from the sorted values.
    """
    values = np.sort(np.asarray(values, float))
    n = len(values)
    return np.sum((2 * np.arange(1, n + 1) - n - 1) * values) / (n * n * values.mean())


def concentration_curve(values, key):
    """The points of a concentration curve, from the heaviest to the lightest user.

    Args:
        values: Each respondent's value.
        key: Each respondent's rank (respondents with the same key are grouped together).

    Returns:
        (x, y): the cumulative shares of respondents and of the total value.
    """
    grouped = (
        pd.DataFrame({"y": values, "key": key})
        .groupby("key")
        .agg(n=("y", "size"), total=("y", "sum"))
    )
    grouped = grouped.sort_index(ascending=False)
    x = np.concatenate([[0], grouped["n"].cumsum() / grouped["n"].sum()])
    y = np.concatenate([[0], grouped["total"].cumsum() / grouped["total"].sum()])
    return x, y


def power_user_sample(data):
    """The power users' base, and its ranking.

    The respondents whose index is defined and who answered every question behind the
    power-user flag and the ranking (tenure, frequency, weekly time, work use). Power users
    rank above everyone else, and within each group by weekly time, then frequency.

    Args:
        data: The prepared core sample.

    Returns:
        (those respondents, their ranking key, the power-user mask).
    """
    data = index_defined(data)
    key = data["power_user_by_usage"] * 100 + usage_key(data)
    data, key = data[key.notna()], key[key.notna()]
    return data, key, data["power_user_by_usage"] == 1


def power_users_gini(base):
    """The numbers of fig13_power_users_gini.

    Respondents are ranked from heaviest to lightest user, with power users first (within
    each group by weekly time, then frequency); each curve is the cumulative share of total
    CBI or harms, over groups of respondents with the same rank. Weekly hours are left out:
    the survey records time in bands, so hours would rest on assumed band midpoints. The
    CBI can be negative, so its Gini is not bounded by 1 in general; here all groups have a
    clearly positive mean.

    Args:
        base: power_user_sample().

    Returns:
        (table, curves): power users' share of respondents, of total CBI and of total
        harms, the Gini coefficients of CBI and harms for power users and for other users
        (each within the group), and the n of each group; the concentration curves
        (measure, x, y).
    """
    data, key, power = base
    rows = [
        {
            "measure": "Respondents",
            "power users' share (%)": 100 * power.mean(),
            "n, power users": int(power.sum()),
            "n, other users": int((~power).sum()),
        }
    ]
    curves = []
    for name, values in {"CBI": data["cbi"], "Harms": data["harms"]}.items():
        rows.append(
            {
                "measure": name,
                "power users' share (%)": 100 * values[power].sum() / values.sum(),
                "per person, power users / others": values[power].mean()
                / values[~power].mean(),
                "Gini, power users": gini(values[power]),
                "Gini, other users": gini(values[~power]),
                "Gini, all": gini(values),
                "n, power users": int(power.sum()),
                "n, other users": int((~power).sum()),
            }
        )
        x, y = concentration_curve(values, key)
        curves.append(pd.DataFrame({"measure": name, "x": x, "y": y}))
    return pd.DataFrame(rows), pd.concat(curves)


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/composite_index/numbers_cbi.csv; aibenefits/report/latex_macros/composite_index.py
# formats them as LaTeX macros. Nothing else in this file reads them.
def quoted_numbers(
    d,
    s,
    main_fits,
    shapley,
    tables,
    new_activity_fits,
    substitution_fits,
    power,
    margin_fits,
):
    """The numbers the text quotes that are not a cell of a results CSV.

    Descriptive statistics are on the core sample d: shares, correlations, means and Gini
    coefficients (the index and its parts where the index is defined; the effects where both
    effects answers are valid), the substitution shares, and the power users' numbers on
    power_user_sample(). Everything from a model, the standardization constants and the
    covariate counts are on the regression sample s.

    Args:
        d: The prepared core sample.
        s: The prepared regression sample.
        main_fits: main_specification()'s fits.
        shapley: main_specification()'s Shapley shares.
        tables: substitution_tables().
        new_activity_fits: new_activity_models().
        substitution_fits: substitution_regression_models().
        power: power_user_sample() of d.
        margin_fits: intensive_and_extensive_models().

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    described = index_defined(d)
    P, U, N, index = (
        described["positive_effects"],
        described["usefulness"],
        described["harms"],
        described["cbi"],
    )
    effects_valid = d[d["b1"].notna() & d["h"].notna()]
    sd = s["cbi"].std(
        ddof=1
    )  # coefficients in index points: the regression sample's SD, not winsorized

    # --- Who benefits: the distribution of net benefits (core sample, index defined)
    rows.append(
        (
            "descriptive_n",
            len(described),
            "core sample, index defined (descriptive statistics)",
        )
    )
    rows.append(
        (
            "both_effects_pct",
            100 * ((effects_valid["b1"] > 0) & (effects_valid["h"] > 0)).mean(),
            "at least one positive and one negative effect (%), core sample, valid effects answers",
        )
    )
    for name, a, b, label in [
        ("positive_usefulness", P, U, "rho(P, U)"),
        ("positive_negative", P, N, "rho(P, N)"),
        ("usefulness_negative", U, N, "rho(U, N)"),
    ]:
        rho, p = stats.pearsonr(a, b)
        rows.append((f"corr_{name}", rho, f"Pearson {label}"))
        rows.append((f"corr_{name}_p", p, f"p-value of Pearson {label}"))
    rows.append(
        ("positive_index_pct", 100 * (index > 0).mean(), "index above zero (%)")
    )
    rows.append(
        ("positive_index_n", int((index > 0).sum()), "index above zero (respondents)")
    )
    for k, name in [(2, "double"), (3, "triple")]:
        rows.append(
            (
                f"positive_index_negative_{name}_pct",
                100 * ((described["benefits"] - k * N) > 0).mean(),
                f"index above zero if negative effects count {name}: (P + U) / 2 - {k} N > 0 (%)",
            )
        )
    rated_positive = sentiment(described)[
        "positive_now"
    ]  # CURRENT_NET strongly/somewhat positive
    rows.append(
        (
            "positive_index_rated_positive_pct",
            100 * rated_positive[index > 0].mean(),
            "rate their chatbot use as positive, index above zero (%)",
        )
    )
    rows.append(
        (
            "other_index_rated_positive_pct",
            100 * rated_positive[index <= 0].mean(),
            "rate their chatbot use as positive, index zero or below (%)",
        )
    )
    rows.append(("mean_benefit", described["benefits"].mean(), "mean of (P + U) / 2"))
    rows.append(("mean_negative", N.mean(), "mean of N"))
    rows.append(("mean_index", index.mean(), "mean index"))
    rows.append(("gini_benefit", gini(described["benefits"]), "Gini of (P + U) / 2"))
    rows.append(("gini_index", gini(index), "Gini of the index"))
    ranked = np.sort(index.to_numpy(float))[::-1]
    rows.append(
        (
            "top_fifth_index_share_pct",
            100 * ranked[: round(0.2 * len(ranked))].sum() / ranked.sum(),
            "share of the summed index held by the top 20% of respondents, ranked by the index (%)",
        )
    )
    rows.append(
        (
            "bottom_half_index_share_pct",
            100 * ranked[len(ranked) - round(0.5 * len(ranked)) :].sum() / ranked.sum(),
            "share of the summed index held by the bottom 50% (%)",
        )
    )

    # --- Who benefits: the main specification (regression sample)
    rows.append(
        (
            "index_mean",
            s["cbi"].mean(),
            "mean of the index, regression sample (not winsorized), "
            "the standardization constant",
        )
    )
    rows.append(
        (
            "index_sd",
            sd,
            "SD of the index, regression sample (not winsorized), the standardization constant",
        )
    )
    rows.append(
        (
            "positive_effect_sd",
            ONE_POSITIVE_EFFECT / sd,
            "one more positive effect (1/16 index point), in SD",
        )
    )
    asian = main_fits["3"].params["race=Asian"]
    rows.append(
        ("asian_index_points", asian * sd, "Asian coefficient, col. 3, in index points")
    )
    rows.append(
        (
            "asian_positive_effects",
            asian * sd / ONE_POSITIVE_EFFECT,
            "Asian coefficient, col. 3, in positive effects",
        )
    )
    for name, regressor in [
        ("black", "race=Black"),
        ("republican", "party=Republican"),
    ]:
        rows.append(
            (
                f"{name}_narrowing_pct",
                100
                * (
                    1
                    - main_fits["3"].params[regressor]
                    / main_fits["1"].params[regressor]
                ),
                f"{regressor} coefficient, col. 1 to col. 3 (% smaller)",
            )
        )
    r2 = main_fits["3"].rsquared
    shares = {group: 100 * value / r2 for group, value in shapley["3"].items()}
    rows.append(
        (
            "shapley_usage_pct",
            shares["Usage characteristics"] + shares[DOMAIN_BLOCK],
            "Shapley share of R^2, col. 3: usage characteristics and categories (%)",
        )
    )
    for name, group in [
        ("usage_characteristics", "Usage characteristics"),
        ("categories", DOMAIN_BLOCK),
        ("demographics", "Demographics"),
        ("chatbot", "Chatbot fixed effects"),
    ]:
        rows.append(
            (
                f"shapley_{name}_pct",
                shares[group],
                f"Shapley share of R^2, col. 3: {group} (%)",
            )
        )
    frequent = [
        main_fits[name].params["frequency=Multiple times a day"] for name in ("2", "3")
    ]
    rows.append(
        (
            "multiple_day_positive_effects",
            frequent[1] * sd / ONE_POSITIVE_EFFECT,
            "multiple times a day, col. 3, in positive effects",
        )
    )
    rows.append(
        (
            "multiple_day_reduction_pct",
            100 * (1 - frequent[1] / frequent[0]),
            "multiple times a day, col. 2 to col. 3 (% smaller)",
        )
    )
    weekly_or_less = (s["frequency"] == "About once a week or less").sum()
    rows.append(
        (
            "weekly_or_less_n",
            int(weekly_or_less),
            "respondents using chatbots once a week or less",
        )
    )
    rows.append(
        (
            "weekly_or_less_pct",
            100 * weekly_or_less / len(s),
            "their share of the regression sample (%)",
        )
    )
    for name, column in [
        ("other_party", "party=Something else"),
        ("gender_other", "gender=Other"),
        ("income_prefer_not", "income=Prefer not to respond"),
        ("race_other", "race=Other"),
    ]:
        rows.append(
            (
                f"{name}_n",
                int(s[column].sum()),
                f"respondents with {column}, regression sample",
            )
        )
    rows.append(
        (
            "less_than_high_school_n",
            int(is_option(s, "EDUCATION", [1]).sum()),
            "respondents without a high school degree (coded below bachelor's), regression sample",
        )
    )

    # --- Substitution (core sample unless stated)
    by_domain = tables["what_ai_replaces"].iloc[:-1]
    by_breadth = tables["benefits_by_breadth"].set_index(["domains", "series"])["mean"]
    pooled = tables["what_ai_replaces"].iloc[-1]
    rows.append(
        (
            "pairs_in_use_n",
            int(pooled["n"] + pooled["n_missing"]),
            "respondent-category pairs in use, with a valid or an invalid substitution answer",
        )
    )
    rows.append(
        (
            "more_useful_min_pct",
            by_domain["more_useful"].min(),
            "AI more useful than what it replaced: lowest category (%)",
        )
    )
    rows.append(
        ("more_useful_max_pct", by_domain["more_useful"].max(), "highest category (%)")
    )
    for label, word in zip(
        BREADTH_LABELS, ["one", "two", "three", "four", "five_plus"]
    ):
        gap = (
            by_breadth[(label, "Replaced a professional or paid product")]
            - by_breadth[(label, "Did not")]
        )
        rows.append(
            (
                f"market_gap_{word}_sd",
                gap,
                f"index gap, replaced a market input vs not, {label} categories (SD)",
            )
        )
    compared = replacement_sample(d)
    rows.append(
        (
            "replacement_n",
            len(compared),
            "respondents in the benefits-by-replacement comparisons: core sample, index defined, "
            "at least one category with a valid substitution answer",
        )
    )
    standardized = standardize(compared["cbi"])
    market = (compared["share_professional"] > 0) | (compared["share_paid_product"] > 0)
    broad = compared["n_domains"] >= 4
    rows.append(
        (
            "market_gap_four_or_more_sd",
            standardized[broad & market].mean() - standardized[broad & ~market].mean(),
            "index gap, replaced a market input vs not, 4 or more categories pooled (SD)",
        )
    )
    favorable = compared_pairs = 0
    for key in DOMAIN_KEYS.values():
        valid = d[d[f"valid_{key}"] == 1]
        other = (
            sum(
                valid[f"replaced_{name}_{key}"] == 1
                for name in SUBSTITUTE_LABELS
                if name not in ("professional", "paid_product")
            )
            > 0
        )
        alone = valid[
            market_replaced(valid, key) & ~other & (valid[f"compared_{key}"] == 1)
        ]
        favorable += alone[f"more_useful_{key}"].sum()
        compared_pairs += len(alone)
    rows.append(
        (
            "paid_alone_more_useful_pct",
            100 * favorable / compared_pairs,
            "AI more useful, over the respondent-category pairs where AI replaced only a professional "
            "or a paid product (%, core sample)",
        )
    )
    rows.append(
        (
            "saved_time_pct",
            100 * d["benefit_saved_time"].mean(),
            "report that it saved them time (%), core sample, valid positive-effects answers",
        )
    )

    # --- Substitution: the new-activity and substitution regressions tables (regression sample)
    new_activity = [
        fit.params["has_new_activity"] for fit in new_activity_fits.values()
    ]
    rows.append(
        (
            "new_activity_coef_min",
            min(new_activity),
            "has a new activity, new-activity table: smallest coefficient (SD)",
        )
    )
    rows.append(
        ("new_activity_coef_max", max(new_activity), "largest coefficient (SD)")
    )
    rows.append(
        (
            "new_activity_p_min",
            min(fit.pvalues["has_new_activity"] for fit in new_activity_fits.values()),
            "has a new activity: smallest p-value across the columns",
        )
    )
    market = [substitution_fits[name].params["share_market"] for name in ("1", "2")]
    rows.append(
        (
            "market_input_drop_pct",
            100 * (1 - market[1] / market[0]),
            "market input share, substitution regressions col. 1 to col. 2 (% smaller)",
        )
    )
    professional = [
        substitution_fits[name].params["share_professional"] for name in ("3", "4")
    ]
    rows.append(
        (
            "professional_share_coef_min",
            min(professional),
            "professional share, substitution regressions cols. 3-4: smaller coefficient (SD)",
        )
    )
    rows.append(
        ("professional_share_coef_max", max(professional), "larger coefficient (SD)")
    )

    # --- Usage intensity
    base, _, is_power = power
    five_hours = (base["time_band"] == 5).where(base["time_band"].notna())
    rows.append(
        (
            "power_users_five_hours_pct",
            100 * five_hours[is_power].mean(),
            "power users spending 5+ hours a week (%)",
        )
    )
    rows.append(
        (
            "other_users_five_hours_pct",
            100 * five_hours[~is_power].mean(),
            "other users spending 5+ hours a week (%)",
        )
    )
    for group, label in enumerate(WEEKLY_TIME_LABELS):
        rows.append(
            (
                f"time_group_{group}_n",
                int((s["time_band"] == group).sum()),
                f"respondents: {label}",
            )
        )
    first = margin_fits["1"].params
    rows.append(
        (
            "last_step_sd",
            first["time_5"] - first["time_3"],
            "1-3 hours to 5 hours or more, col. 1 (SD)",
        )
    )
    rows.append(
        (
            "first_step_positive_effects",
            first["time_1"] * sd / ONE_POSITIVE_EFFECT,
            "under 15 to 15-30 minutes, col. 1, in positive effects",
        )
    )
    rows.append(
        (
            "last_step_positive_effects",
            (first["time_5"] - first["time_3"]) * sd / ONE_POSITIVE_EFFECT,
            "1-3 hours to 5 hours or more, col. 1, in positive effects",
        )
    )
    shrink = [
        100 * (1 - margin_fits["2"].params[f"time_{group}"] / first[f"time_{group}"])
        for group in range(1, 6)
    ]
    rows.append(
        (
            "shrink_min_pct",
            min(shrink),
            "time coefficients, col. 1 to col. 2: smallest drop (%)",
        )
    )
    rows.append(("shrink_max_pct", max(shrink), "largest drop (%)"))
    average = linear_combination(margin_fits["2"], AVERAGE_CATEGORY)["estimate"]
    rows.append(
        (
            "category_positive_effects",
            average * sd / ONE_POSITIVE_EFFECT,
            "average category coefficient, col. 2, in positive effects",
        )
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
    p = argparse.ArgumentParser(
        description="The benefits index: who benefits, substitution and usage intensity."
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
        help="outputs folder; results/composite_index/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Run the three parts and write results/ under --out-dir.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "composite_index"
    d = recode(
        pd.read_csv(
            args.descriptive_sample, low_memory=False, float_precision="round_trip"
        )
    )
    s = recode(pd.read_csv(args.sample, low_memory=False, float_precision="round_trip"))
    # Prepared separately, so the regression sample's centered variables are centered within it
    d, s = prepare_variables(d), prepare_variables(s)
    print(f"Respondents: {len(d):,} (core), {len(s):,} (regression)")

    # Who benefits?
    main_fits, shapley = main_specification(s)
    wald = wald_tests(main_fits)
    # Substitution
    substitution = substitution_tables(d)
    new_activity_fits = new_activity_models(s)
    substitution_fits = substitution_regression_models(s)
    # Usage intensity
    margin_fits = intensive_and_extensive_models(s)
    margin_coefficients, margin_fit, margin_tests = intensive_extensive_margins(
        margin_fits, full_interactions_test(s)
    )
    power = power_user_sample(d)
    gini_table, curves = power_users_gini(power)

    results.mkdir(parents=True, exist_ok=True)
    summary_statistics(index_defined(d)).to_csv(
        results / "summary_statistics.csv", index=False
    )
    main_coefficients, main_fit = model_tables(main_fits, shapley)
    main_coefficients.to_csv(
        results / "main_specification_coefficients.csv", index=False
    )
    main_fit.to_csv(results / "main_specification_fit.csv", index=False)
    wald.to_csv(results / "main_specification_wald_tests.csv", index=False)
    for name, table in substitution.items():
        table.to_csv(results / f"{name}.csv", index=False)
    # The respondents with a new activity in each model, a row of the new-activity table
    with_new = {
        name: {
            "n_new_activity": int(
                s.loc[fit.model.data.row_labels, "has_new_activity"].sum()
            )
        }
        for name, fit in new_activity_fits.items()
    }
    new_activity_coefficients, new_activity_fit = model_tables(
        new_activity_fits, with_new
    )
    new_activity_coefficients.to_csv(
        results / "new_activity_coefficients.csv", index=False
    )
    new_activity_fit.to_csv(results / "new_activity_fit.csv", index=False)
    substitution_coefficients, substitution_fit = model_tables(substitution_fits)
    substitution_coefficients.to_csv(
        results / "substitution_regressions_coefficients.csv", index=False
    )
    substitution_fit.to_csv(results / "substitution_regressions_fit.csv", index=False)
    margin_coefficients.to_csv(
        results / "intensive_extensive_margins_coefficients.csv", index=False
    )
    margin_fit.to_csv(results / "intensive_extensive_margins_fit.csv", index=False)
    margin_tests.to_csv(results / "intensive_extensive_margins_tests.csv", index=False)
    gini_table.to_csv(results / "power_users_gini.csv", index=False)
    curves.to_csv(results / "power_users_concentration_curves.csv", index=False)
    numbers = quoted_numbers(
        d,
        s,
        main_fits,
        shapley,
        substitution,
        new_activity_fits,
        substitution_fits,
        power,
        margin_fits,
    )
    numbers.to_csv(results / "numbers_cbi.csv", index=False)

    left_out = len(index_defined(d)) - len(power[0])
    print(
        f"Power users: {left_out} respondents with a blank tenure, frequency, weekly time or work use left out"
    )
    print(gini_table.round(3).to_string(index=False))
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
