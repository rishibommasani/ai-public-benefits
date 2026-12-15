"""How much, and for which household activities, do current users use chatbots?

1. Weekly time spent by frequency of use (row percentages, all eight time bins)
2. Adoption of each household activity, with 95% Wilson intervals
3. Co-occurrence of the activities: lift and phi for each pair
4. Breadth: the number of activities used (0-10)
5. Adoption and usefulness: each activity's adoption, and the share of its users who
   rate it very or extremely useful

Reads --sample (default core_sample.csv; all rows, unweighted). Writes CSVs to
<out-dir>/results/adoption_benefits/: time_spent_crosstab, activity_adoption,
activity_cooccurrence, breadth and activity_usefulness, and numbers_activity_use, the
numbers the text quotes that no other CSV holds (the quoted_numbers section), which
aibenefits/report/latex_macros/adoption_benefits.py writes as LaTeX macros.

Run it from the repo root with:

    uv run python -m aibenefits.analysis.adoption_benefits.run_activity_use [--sample PATH] [--out-dir DIR]
"""

import argparse
from pathlib import Path

import pandas as pd

from aibenefits.analysis.adoption_benefits.data import (
    DOMAIN_NUMBER,
    activity_order,
    recode,
)
from aibenefits.analysis.utils.recode import (
    DOMAIN_INDICATORS,
    DOMAIN_KEYS,
    option_number,
    wording,
)
from aibenefits.analysis.utils.results import numbers_table, share_row
from aibenefits.config import OUTPUTS, PROCESSED
from aibenefits.sample.codebook import CODEBOOK

ALL_RESPONDENTS = "All respondents"
# USE_TIME_WEEK options: up to "30 minutes to 1 hour", and from "5-10 hours"
AT_MOST_ONE_HOUR, FIVE_HOURS_PLUS = 3, 6
# USE_FREQUENCY options used at least daily: multiple times a day, about once a day
DAILY = [1, 2]
# Usefulness 2 ("Moderately useful") or more on the 0-4 scale
MODERATELY_USEFUL = 2
# The activities' usefulness columns (0-4), in the survey's order (DOMAIN_KEYS)
USEFULNESS_COLS = [f"useful_{key}" for key in DOMAIN_KEYS.values()]


# ---------------------------------------------------------------- time spent
def time_spent(df):
    """Weekly time spent (USE_TIME_WEEK) by frequency of use (USE_FREQUENCY), long.

    Args:
        df: The recoded sample.

    Returns:
        One row per frequency (and "All respondents") and time bin: the count, the row's
        n, the row percentage, the row's share of the sample (100 for all respondents) and
        the row's blank weekly times (n_missing: left out of n, the shared rule,
        utils/recode.py).
    """
    frequency = option_number(df, "USE_FREQUENCY")
    time = option_number(df, "USE_TIME_WEEK")
    answered = time.notna()
    groups = [
        (number, label, frequency == number)
        for number, label in CODEBOOK["USE_FREQUENCY"].items()
    ]
    groups.append((pd.NA, ALL_RESPONDENTS, pd.Series(True, index=df.index)))
    rows = []
    for row_order, (number, label, rows_in) in enumerate(groups, start=1):
        n_row = int((rows_in & answered).sum())
        counts = time[rows_in].value_counts()
        for time_number, time_label in CODEBOOK["USE_TIME_WEEK"].items():
            count = int(counts.get(time_number, 0))
            rows.append(
                {
                    "row_order": row_order,
                    "frequency_number": number,
                    "frequency": label,
                    "time_number": time_number,
                    "time_bin": time_label,
                    "count": count,
                    "n": n_row,
                    "n_missing": int(time[rows_in].isna().sum()),
                    "row_pct": 100 * count / n_row,
                    "row_share_pct": 100 * n_row / answered.sum(),
                }
            )
    table = pd.DataFrame(rows)
    table["frequency_number"] = table["frequency_number"].astype("Int64")
    return table


# ---------------------------------------------------------------- activities
def activity_adoption(df):
    """Each activity's adoption among the users who answered, most used first.

    Args:
        df: The recoded sample.

    Returns:
        One row per activity: key, number, label, the share_row columns and n_missing (the
        blank answers).
    """
    rows = []
    for key in activity_order(df):
        rows.append(
            {
                "key": key,
                "number": DOMAIN_NUMBER[key],
                "label": wording(f"use_{key}"),
                **share_row(df[f"use_{key}"].sum(), df[f"use_{key}"].count()),
                "n_missing": int(df[f"use_{key}"].isna().sum()),
            }
        )
    return pd.DataFrame(rows)


def activity_cooccurrence(df):
    """Each pair of activities (in survey order): joint use, lift and phi.

    Lift is the joint share over the product of the two shares (1 = independence); phi
    is the Pearson correlation of the two 0/1 indicators. A pair needs both answers, so
    the table is over the respondents who answered every activity.

    Args:
        df: The recoded sample.

    Returns:
        One row per ordered pair: i, j, the two labels, joint_n, n, the shares, lift, phi
        and shown (which the figure draws: lift below the diagonal, phi above it).
    """
    X = df[DOMAIN_INDICATORS].dropna()
    n = len(X)
    share = X.mean()
    phi = X.corr()
    rows = []
    for i, key_i in DOMAIN_KEYS.items():
        for j, key_j in DOMAIN_KEYS.items():
            a, b = f"use_{key_i}", f"use_{key_j}"
            joint = int((X[a] * X[b]).sum())
            rows.append(
                {
                    "i": i,
                    "j": j,
                    "row_label": wording(f"use_{key_i}"),
                    "col_label": wording(f"use_{key_j}"),
                    "joint_n": joint,
                    "n": n,
                    "share_i_pct": 100 * share[a],
                    "share_j_pct": 100 * share[b],
                    "joint_pct": 100 * joint / n,
                    "lift": (joint / n) / (share[a] * share[b])
                    if i != j
                    else float("nan"),
                    "phi": float(phi.loc[a, b]) if i != j else float("nan"),
                    "shown": "diagonal" if i == j else ("lift" if i > j else "phi"),
                }
            )
    return pd.DataFrame(rows)


def breadth(df):
    """The share of users of each number of activities, 0 to 10, over the users who answered.

    Args:
        df: The recoded sample.

    Returns:
        One row per number of activities: n_categories, the share_row columns and
        n_missing (the blank answers).
    """
    counts = df["n_domains"].value_counts()
    missing = int(df["n_domains"].isna().sum())
    rows = [
        {
            "n_categories": b,
            **share_row(counts.get(float(b), 0), df["n_domains"].count()),
            "n_missing": missing,
        }
        for b in range(len(DOMAIN_KEYS) + 1)
    ]
    return pd.DataFrame(rows)


def activity_usefulness(df):
    """Each activity's adoption and the share of its users who find it very useful.

    Args:
        df: The recoded sample.

    Returns:
        Two rows per activity, most used first: its adoption among the users who answered
        (series "adoption"), and the share of its users that rate it very or extremely
        useful, over those who rated it (series "very_useful"); each with key, number,
        label, the share_row columns and n_missing (the shared rule, utils/recode.py: a
        blank answer is counted in n_missing).
    """
    rows = []
    for key in activity_order(df):
        base = {
            "key": key,
            "number": DOMAIN_NUMBER[key],
            "label": wording(f"use_{key}"),
        }
        use = df[f"use_{key}"]
        rows.append(
            {
                **base,
                "series": "adoption",
                **share_row(use.sum(), use.count()),
                "n_missing": int(use.isna().sum()),
            }
        )
        very_useful = df.loc[use == 1, f"very_useful_{key}"]
        rows.append(
            {
                **base,
                "series": "very_useful",
                **share_row(very_useful.sum(), very_useful.count()),
                "n_missing": int(very_useful.isna().sum()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/adoption_benefits/numbers_activity_use.csv;
# aibenefits/report/latex_macros/adoption_benefits.py formats them as LaTeX macros. Nothing else in
# this file reads them.
def rank_correlations(df):
    """Spearman correlations of breadth with frequency and weekly time, and the partial one.

    Args:
        df: The recoded sample.

    Returns:
        (rho breadth-frequency, rho breadth-time, rho breadth-time given frequency), over
        the respondents with all three answers; frequency is scored so that higher is more
        often, and the partial correlation is that of the ranks.
    """
    ranks = (
        pd.DataFrame(
            {
                "breadth": df["n_domains"],
                "frequency": len(CODEBOOK["USE_FREQUENCY"])
                + 1
                - option_number(df, "USE_FREQUENCY"),
                "time": option_number(df, "USE_TIME_WEEK"),
            }
        )
        .dropna()
        .rank()
        .corr()
    )
    bf, bt, ft = (
        ranks.loc["breadth", "frequency"],
        ranks.loc["breadth", "time"],
        ranks.loc["frequency", "time"],
    )
    return bf, bt, (bt - bf * ft) / ((1 - bf**2) * (1 - ft**2)) ** 0.5


def quoted_numbers(df, tables):
    """The numbers the text quotes that are not a cell of a results CSV.

    All on the core sample, over the valid answers (the shared rule, utils/recode.py).

    Args:
        df: The recoded core sample.
        tables: The results tables of main(), by name.

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    crosstab = tables["time_spent_crosstab"]
    everyone = crosstab[crosstab["frequency"] == ALL_RESPONDENTS]

    # --- Time spent
    rows.append(
        (
            "at_most_one_hour_pct",
            everyone.loc[everyone["time_number"] <= AT_MOST_ONE_HOUR, "row_pct"].sum(),
            "spend at most one hour a week (%)",
        )
    )
    rows.append(
        (
            "five_hours_plus_pct",
            everyone.loc[everyone["time_number"] >= FIVE_HOURS_PLUS, "row_pct"].sum(),
            "spend five hours a week or more (%)",
        )
    )
    daily = crosstab[crosstab["frequency_number"].isin(DAILY)]
    low_time = daily.loc[daily["time_number"] <= AT_MOST_ONE_HOUR, "count"].sum()
    rows.append(
        (
            "daily_at_most_one_hour_pct",
            100 * low_time / daily.drop_duplicates("frequency")["n"].sum(),
            "of those using chatbots at least daily, spend at most one hour a week (%)",
        )
    )

    # --- Household activities
    adoption = tables["activity_adoption"]["share_pct"]
    rows.append(
        ("min_adoption_pct", adoption.min(), "adoption of the least used category (%)")
    )
    rows.append(
        (
            "min_nonadoption_pct",
            100 - adoption.max(),
            "share not using the most used category: every category's non-users are at least this (%)",
        )
    )

    # --- Breadth
    shares = tables["breadth"].set_index("n_categories")["share_pct"]
    rows.append(
        ("breadth_median", df["n_domains"].median(), "median number of categories used")
    )
    rows.append(
        (
            "breadth_two_plus_pct",
            shares[shares.index >= 2].sum(),
            "use two or more categories (%)",
        )
    )
    rows.append(
        (
            "breadth_five_plus_pct",
            shares[shares.index >= 5].sum(),
            "use five or more categories (%)",
        )
    )
    frequency, time, partial = rank_correlations(df)
    rows.append(
        (
            "rho_breadth_frequency",
            frequency,
            "Spearman rho, breadth and usage frequency",
        )
    )
    rows.append(("rho_breadth_time", time, "Spearman rho, breadth and weekly time"))
    rows.append(
        (
            "partial_rho_breadth_time",
            partial,
            "Spearman rho, breadth and weekly time given frequency (partial)",
        )
    )

    # --- Usefulness
    any_moderate = (df[USEFULNESS_COLS] >= MODERATELY_USEFUL).any(axis=1)
    rated = pd.concat(
        [
            df[f"useful_{key}"].notna() | (df[f"use_{key}"] == 0)
            for key in DOMAIN_KEYS.values()
        ],
        axis=1,
    ).all(axis=1)
    known = any_moderate | rated  # one moderately useful, or every category used rated
    rows.append(
        (
            "moderately_useful_any_n",
            int(any_moderate.sum()),
            "rate the chatbot at least moderately useful for at least one category",
        )
    )
    rows.append(
        ("moderately_useful_base_n", int(known.sum()), "respondents in the denominator")
    )
    rows.append(
        (
            "moderately_useful_any_pct",
            100 * any_moderate.sum() / known.sum(),
            "their share (%)",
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
        description="Household activity use: time spent, adoption, co-occurrence, breadth and usefulness."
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
        help="outputs folder; results/adoption_benefits/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Tabulate household activity use and write the tables.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "adoption_benefits"
    df = recode(
        pd.read_csv(args.sample, low_memory=False, float_precision="round_trip")
    )

    tables = {
        "time_spent_crosstab": time_spent(df),
        "activity_adoption": activity_adoption(df),
        "activity_cooccurrence": activity_cooccurrence(df),
        "breadth": breadth(df),
        "activity_usefulness": activity_usefulness(df),
    }
    results.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(results / f"{name}.csv", index=False)
    numbers = quoted_numbers(df, tables)
    numbers.to_csv(results / "numbers_activity_use.csv", index=False)

    print(f"Sample: {args.sample}")
    print(f"Respondents: {len(df):,}")
    print(f"Results: {results}")
    print("\n=== Adoption ===")
    print(
        tables["activity_adoption"][["label", "k", "n", "share_pct"]].to_string(
            index=False, float_format="{:.3f}".format
        )
    )
    print("\n=== Breadth ===")
    print(
        tables["breadth"][["n_categories", "k", "share_pct"]].to_string(
            index=False, float_format="{:.3f}".format
        )
    )
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
