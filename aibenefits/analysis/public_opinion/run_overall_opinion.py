"""How do respondents evaluate the current and future impacts of their AI chatbot use?

1. Overall distribution and mean for each rating
2. Current x future cross-tab and agreement summary
3. Model of the three-year rating given the current rating

A rating's distribution and mean are over the respondents who gave it (the shared rule,
utils/recode.py: a blank rating is counted in n_missing); the cross-tab and agreement,
which pair the two ratings, are over the respondents who gave both; the model is on its
complete cases, with its n. The model coefficients carry nominal p, not corrected for
multiple testing; the proportional-odds test is a single test.

Reads --sample (default core_sample.csv). Writes CSVs to <out-dir>/results/public_opinion/,
and numbers_overall_opinion.csv: the numbers the text quotes that no results CSV holds (the
quoted_numbers section), which aibenefits/report/latex_macros/public_opinion.py formats as LaTeX
macros.

Run it from the repo root with:

    uv run python -m aibenefits.analysis.public_opinion.run_overall_opinion [--sample PATH] [--out-dir DIR]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from aibenefits.analysis.public_opinion.data import FREQ_SCORE, recode
from aibenefits.analysis.utils.recode import add_columns, dummies
from aibenefits.analysis.utils.results import coefficient_table, crosstab, numbers_table
from aibenefits.analysis.utils.stats import design, fit_model
from aibenefits.config import OUTPUTS, PROCESSED
from aibenefits.sample.codebook import NET_SCORE

# Net-impact score (utils.recode.sentiment) -> label, 1 = "Strongly negative" ...
# 5 = "Strongly positive"
SCORE_LABELS = {
    score: label for label, score in sorted(NET_SCORE.items(), key=lambda item: item[1])
}
LABEL_ORDER = [SCORE_LABELS[i] for i in range(1, 6)]
# The current rating as a categorical predictor of the three-year rating, neutral the reference
NEUTRAL = SCORE_LABELS[3]
CURRENT_LEVELS = [NEUTRAL, *(label for label in LABEL_ORDER if label != NEUTRAL)]


# ---------------------------------------------------------------- labels
def add_labels(df):
    """Add the two ratings' labels.

    Args:
        df: The recoded sample.

    Returns:
        A copy of df with current_label and future_label (SCORE_LABELS; NaN if blank).
    """
    return add_columns(
        df,
        {
            "current_label": df["current"].map(SCORE_LABELS),
            "future_label": df["future"].map(SCORE_LABELS),
        },
    )


# ---------------------------------------------------------------- distributions
def distribution_table(df):
    """Each rating's distribution over the five scores, and its mean.

    Args:
        df: The recoded sample.

    Returns:
        One row per rating and score: rating, score, label, n, pct, mean and n_missing.
    """
    rows = []
    for outcome, label in [("current", "Current"), ("future", "Three-year")]:
        missing = int(df[outcome].isna().sum())
        for score in range(1, 6):
            count = int((df[outcome] == score).sum())
            rows.append(
                dict(
                    rating=label,
                    score=score,
                    label=SCORE_LABELS[score],
                    n=count,
                    pct=100 * count / df[outcome].count(),
                    mean=df[outcome].mean(),
                    n_missing=missing,
                )
            )
    return pd.DataFrame(rows)


def agreement_summary(df):
    """How the two ratings agree, over the respondents who gave both.

    Args:
        df: The recoded sample.

    Returns:
        A one-row DataFrame: n, the two means, the shares with the same, a more positive
        and a more negative three-year rating, and the correlation.
    """
    df = df.dropna(subset=["current", "future"])
    same = df["current"] == df["future"]
    return pd.DataFrame(
        [
            {
                "n": len(df),
                "mean_current": df["current"].mean(),
                "mean_future": df["future"].mean(),
                "pct_same": 100 * same.mean(),
                "pct_future_more_positive": 100 * (df["future"] > df["current"]).mean(),
                "pct_future_more_negative": 100 * (df["future"] < df["current"]).mean(),
                "corr": df["current"].corr(df["future"]),
            }
        ]
    )


# ---------------------------------------------------------------- cross-tab
def crosstab_counts(df):
    """The current x three-year cross-tab of counts.

    Args:
        df: The recoded sample.

    Returns:
        A DataFrame, rows the current rating and columns the three-year rating, in
        LABEL_ORDER.
    """
    return crosstab(df["current_label"], df["future_label"], LABEL_ORDER).rename_axis(
        index="current", columns="future"
    )


def crosstab_row_pct(counts):
    """The cross-tab as row percentages.

    Args:
        counts: crosstab_counts().

    Returns:
        Each cell as a percentage of its current-rating row.
    """
    return counts.div(counts.sum(axis=1), axis=0) * 100


def crosstab_long(counts):
    """The cross-tab with one row per cell.

    Args:
        counts: crosstab_counts().

    Returns:
        One row per (current, future) cell: the two scores and labels, the count, the
        current-row n and the row percent.
    """
    score = {label: s for s, label in SCORE_LABELS.items()}
    row_n = counts.sum(axis=1)
    row_pct = crosstab_row_pct(counts)
    rows = []
    for cur in LABEL_ORDER:
        for fut in LABEL_ORDER:
            rows.append(
                dict(
                    current_score=score[cur],
                    current_label=cur,
                    future_score=score[fut],
                    future_label=fut,
                    count=int(counts.loc[cur, fut]),
                    row_n=int(row_n[cur]),
                    row_pct=float(row_pct.loc[cur, fut]),
                )
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model
def proportional_odds_test(df, ordinal_fit):
    """Likelihood-ratio test of proportional odds for future ~ current (categorical).

    With a single categorical predictor, the model without the proportional-odds
    restriction is saturated: one free distribution of the future rating per current
    rating, whose log-likelihood is sum n_ij log(n_ij / n_i) over the current x future
    table. Zero cells contribute 0, so the test needs no per-cut binary logits (which
    are separated at the extreme cuts of this sparse table and have no finite MLE).
    LR = 2 (l_saturated - l_PO), with df = R (C - 1) - (C - 1) - (R - 1) for R current
    and C future ratings.

    Args:
        df: The recoded sample.
        ordinal_fit: The proportional-odds logit of the future rating on the current one.

    Returns:
        A dict: test, statistic, df and p.
    """
    table = crosstab(df["current_label"], df["future"], levels=None).to_numpy(
        dtype=float
    )
    rows, cols = table.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        cell = np.where(
            table > 0, table * np.log(table / table.sum(axis=1, keepdims=True)), 0.0
        )
    statistic = 2 * (float(cell.sum()) - ordinal_fit.llf)
    df_test = rows * (cols - 1) - (cols - 1) - (rows - 1)
    return dict(
        test="LR vs saturated",
        statistic=statistic,
        df=df_test,
        p=float(chi2.sf(statistic, df_test)),
    )


def future_given_current(df):
    """The model of the three-year rating given the current rating.

    An ordinal logit of the future rating on the current one (neutral the reference) if
    proportional odds holds (proportional_odds_test, p >= 0.05); otherwise OLS of the 1-5
    future score on the current score, and OLS on the current rating's levels for the gaps
    vs neutral.

    Args:
        df: The recoded sample.

    Returns:
        A dict of tables: proportional_odds (model, test, statistic, df, p), model (the
        coefficients) and, for OLS, model_by_level.
    """
    current = pd.DataFrame(
        dummies(df["current_label"], CURRENT_LEVELS, "current_label")
    )
    ordinal, _ = fit_model(
        "ordinal", *design(df["future"], current, list(current), constant=False)
    )
    test = proportional_odds_test(df, ordinal)
    if test["p"] >= 0.05:
        return {
            "proportional_odds": pd.DataFrame([dict(model="ordinal", **test)]),
            "model": coefficient_table(ordinal),
        }
    fit, set_aside = fit_model("ols", *design(df["future"], df, ["current"]))
    by_level, by_level_set_aside = fit_model(
        "ols", *design(df["future"], current, list(current))
    )
    return {
        "proportional_odds": pd.DataFrame([dict(model="ols", **test)]),
        "model": coefficient_table(fit, set_aside),
        "model_by_level": coefficient_table(by_level, by_level_set_aside),
    }


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/public_opinion/numbers_overall_opinion.csv;
# aibenefits/report/latex_macros/public_opinion.py formats them as LaTeX macros. Nothing else in
# this file reads them.
# Usage-frequency levels as parts of number names, in FREQ_SCORE order
FREQUENCY_KEYS = dict(
    zip(FREQ_SCORE, ["weekly_or_less", "few_times_week", "once_day", "multiple_day"])
)


def quoted_numbers(df, distributions):
    """The numbers the text quotes that are not a cell of a results CSV.

    Every share is over the respondents who gave the rating (the core sample, a blank
    rating set aside), as in distribution_table().

    Args:
        df: The recoded sample.
        distributions: distribution_table(df).

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    # --- The views of adopters: negative (1 or 2) and positive (4 or 5) answers
    for rating, name in [("Current", "current"), ("Three-year", "future")]:
        pct = distributions[distributions["rating"] == rating].set_index("score")["pct"]
        rows.append(
            (
                f"{name}_negative_pct",
                pct[1] + pct[2],
                f"{rating} rating strongly or somewhat negative (%)",
            )
        )
        rows.append(
            (
                f"{name}_positive_pct",
                pct[4] + pct[5],
                f"{rating} rating somewhat or strongly positive (%)",
            )
        )

    # --- Positive current rating by usage frequency
    for level, key in FREQUENCY_KEYS.items():
        rated = df.loc[(df["frequency"] == level) & df["current"].notna(), "current"]
        rows.append(
            (
                f"current_positive_{key}_pct",
                100 * (rated >= 4).mean(),
                f"current rating somewhat or strongly positive, using chatbots {level.lower()} (%)",
            )
        )
        rows.append(
            (
                f"current_positive_{key}_n",
                len(rated),
                f"respondents using chatbots {level.lower()} with a rating",
            )
        )
    return numbers_table(rows)


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    """The command-line options.

    Args:
        argv: The arguments (default: sys.argv).

    Returns:
        The parsed options: sample and out_dir.
    """
    p = argparse.ArgumentParser(
        description="Overall opinion: current and future impact ratings and their cross-tab."
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=PROCESSED / "core_sample.csv",
        help="analytic sample to read (default: %(default)s)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS,
        help="outputs folder; results/public_opinion/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Tabulate the ratings, fit the model and write the tables.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "public_opinion"
    df = add_labels(
        recode(pd.read_csv(args.sample, low_memory=False, float_precision="round_trip"))
    )

    counts = crosstab_counts(df)
    model = future_given_current(df)
    tables = {
        "overall_distributions": distribution_table(df),
        "overall_agreement": agreement_summary(df),
        "overall_crosstab_counts": counts.reset_index(),
        "overall_crosstab_row_pct": crosstab_row_pct(counts).reset_index(),
        "overall_crosstab_long": crosstab_long(counts),
        **{f"overall_{name}": table for name, table in model.items()},
    }
    results.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(results / f"{name}.csv", index=False)
    numbers = quoted_numbers(df, tables["overall_distributions"])
    numbers.to_csv(results / "numbers_overall_opinion.csv", index=False)

    print(f"Sample: {args.sample}")
    print(f"Respondents: {len(df):,}")
    print(f"Results: {results}")
    print("\n=== Distributions ===")
    print(tables["overall_distributions"].to_string(index=False))
    print("\n=== Agreement ===")
    print(tables["overall_agreement"].round(3).to_string(index=False))
    print("\n=== Cross-tab (counts) ===")
    print(counts.to_string())
    print("\n=== Cross-tab (row %) ===")
    print(crosstab_row_pct(counts).round(1).to_string())
    test = tables["overall_proportional_odds"].iloc[0]
    print(
        "\n=== Proportional odds (future ~ current): LR test against the saturated model ==="
    )
    print(
        f"chi2({test['df']}) = {test['statistic']:.2f}, p = {test['p']:.4g}; model: {test['model']}"
    )
    for name in ["overall_model", "overall_model_by_level"]:
        if name in tables:
            print(f"\n=== {name} ===")
            print(
                tables[name][["term", "estimate", "ci_lo", "ci_hi", "p"]].to_string(
                    index=False
                )
            )
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
