"""Group comparisons: lapsed users vs current and light current users.

Groups: current (currently uses a chatbot), light (current users who use a chatbot about
once a week or less, a subset of current), lapsed (used a chatbot, but not in the last 90
days), and all (current + lapsed).

Purely descriptive, on the descriptive sample (core_sample_with_lapsed.csv). For each
measure and group: n (the valid answers; a blank answer, or an effects answer failing a
quality check, is counted in n_missing; a refusal is an answer), k (selected, or the sum for
counts) and the share (%) or the mean, at full precision (the shared rule, utils/recode.py).
Tests are over the same answers. Tests, lapsed vs current and lapsed vs light current users:
  profile:          Fisher's exact; BH within the demographics and within the breadth items
                    (the breadth family vs light users also holds "any benefit" and "positive now")
  measures:         Fisher's exact; BH across the five measures within each comparison
  chatbots tried:   Mann-Whitney (number tried) and Fisher's exact (second chatbot); BH across the two

Outputs (under --out-dir, in results/lapsed_users/): group_sizes.csv, group_profile.csv,
group_benefits_harms.csv, group_measures.csv, group_chatbots_tried.csv, chatbots_tried_tests.csv,
and numbers_group_comparisons.csv (numbers the text quotes that no other CSV holds: the
quoted_numbers section), which aibenefits/report/latex_macros/lapsed_users.py writes as LaTeX macros.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aibenefits.analysis.lapsed_users.data import BENEFIT_COLS, HARM_COLS, recode
from aibenefits.analysis.utils.recode import is_option, wording
from aibenefits.analysis.utils.results import numbers_table
from aibenefits.analysis.utils.stats import bh, group_comparison
from aibenefits.config import OUTPUTS, PROCESSED

GROUPS = ["current", "light", "lapsed"]
COMPARISONS = ["current", "light"]
# The profile's items by panel; the light-current tests are run for the breadth panel only
PROFILE = {
    "demographics": [
        "age_18_34",
        "female",
        "ba_plus",
        "income=100k+",
        "party=Republican",
    ],
    "breadth": [
        "tried_one",
        "tried_3plus",
        "second_chatbot",
        "domains_3plus",
        "domains_none",
        "work_use",
        "tenure_1y",
    ],
}
# Further tests in the breadth family vs light current users (as in breadth_vs_light.csv)
EXTRA_LIGHT_FAMILY = ["any_benefit", "positive_now"]
MEASURES = [
    "positive_now",
    "positive_future",
    "second_chatbot",
    "tried_3plus",
    "benefits_3plus",
]
# Benefits and negative effects: (block, row_type, variable, item), with each block's count
EFFECT_ROWS = (
    [("benefit", "item", col, wording(col)) for col in BENEFIT_COLS]
    + [
        ("benefit", "any", "any_benefit", "Any benefit"),
        ("benefit", "average", "n_benefits", "Average number of benefits"),
    ]
    + [("negative", "item", col, wording(col)) for col in HARM_COLS]
    + [
        ("negative", "any", "any_negative", "Any negative effect"),
        ("negative", "average", "n_harms", "Average number of negative effects"),
    ]
)


# ---------------------------------------------------------------- groups
def group_variables(df):
    """Add the two measures only the group comparisons use.

    Args:
        df: The recoded descriptive sample.

    Returns:
        A copy with benefits_3plus (3+ benefits) and any_negative (any negative effect),
        NaN where the effects answer is not valid.
    """
    return df.assign(
        benefits_3plus=(df["n_benefits"] >= 3)
        .astype(float)
        .where(df["n_benefits"].notna()),
        any_negative=(df["n_harms"] > 0).astype(float).where(df["n_harms"].notna()),
    )


def group_masks(df, groups):
    """The respondents of each group.

    Args:
        df: The recoded descriptive sample.
        groups: Group names: current, light, lapsed or all.

    Returns:
        {group: boolean mask}.
    """
    masks = {
        "current": df["lapsed"] == 0,
        "light": df["light_current"] == 1,
        "lapsed": df["lapsed"] == 1,
        "all": pd.Series(True, index=df.index),
    }
    return {g: masks[g] for g in groups}


def share(df, mask, variable, unit="pct"):
    """A group's share (or mean) of a measure over the valid answers.

    Args:
        df: The descriptive sample.
        mask: The group's respondents.
        variable: The measure's column.
        unit: "pct" (a 0/1 measure, the share in percent) or "count" (the mean).

    Returns:
        A dict: n (valid answers), k (selected, or the sum for counts), value (the share or
        mean) and n_missing (blank or invalid).
    """
    x = df.loc[mask, variable]
    return dict(
        n=int(x.count()),
        k=int(x.sum()),
        value=x.mean() * (100 if unit == "pct" else 1),
        n_missing=int(x.isna().sum()),
    )


def vs_lapsed(df, variable, comparison, test="fisher"):
    """The p-value of lapsed users vs another group on one measure.

    Args:
        df: The descriptive sample.
        variable: The measure's column.
        comparison: The other group (current or light).
        test: "fisher" (a 0/1 measure) or "rank" (a count; Mann-Whitney).

    Returns:
        The p-value (group_comparison).
    """
    masks = group_masks(df, ["lapsed", comparison])
    return group_comparison(
        df.loc[masks["lapsed"], variable],
        df.loc[masks[comparison], variable],
        test=test,
    )["p"]


# ---------------------------------------------------------------- tables
def group_sizes(df):
    """The size of each group.

    Args:
        df: The descriptive sample.

    Returns:
        A DataFrame: group and n, for current, light, lapsed and all.
    """
    sizes = {g: int(m.sum()) for g, m in group_masks(df, GROUPS + ["all"]).items()}
    return pd.DataFrame({"group": list(sizes), "n": list(sizes.values())})


def profile(df):
    """Demographics and breadth of use by group (all users included), with the tests.

    Args:
        df: The descriptive sample.

    Returns:
        One row per item and group: panel, variable, group, n, k, n_missing, share_pct,
        vs_current_p and vs_current_q (BH within the panel), vs_light_p and vs_light_q (the
        breadth panel only; BH with EXTRA_LIGHT_FAMILY).
    """
    tests = []
    for panel, items in PROFILE.items():
        t = pd.DataFrame(index=items)
        t["vs_current_p"] = [vs_lapsed(df, v, "current") for v in items]
        t["vs_current_q"] = bh(t["vs_current_p"])
        t["vs_light_p"] = np.nan
        t["vs_light_q"] = np.nan
        if panel == "breadth":
            t["vs_light_p"] = [vs_lapsed(df, v, "light") for v in items]
            extra = [vs_lapsed(df, v, "light") for v in EXTRA_LIGHT_FAMILY]
            t["vs_light_q"] = bh(list(t["vs_light_p"]) + extra)[: len(items)]
        tests.append(t)
    tests = pd.concat(tests)
    rows = []
    for panel, items in PROFILE.items():
        for variable in items:
            for g, m in group_masks(df, GROUPS + ["all"]).items():
                s = share(df, m, variable)
                rows.append(
                    dict(
                        panel=panel,
                        variable=variable,
                        group=g,
                        n=s["n"],
                        k=s["k"],
                        n_missing=s["n_missing"],
                        share_pct=s["value"],
                        **tests.loc[variable].to_dict(),
                    )
                )
    return pd.DataFrame(rows)


def benefits_harms(df):
    """Each benefit and negative effect, "any" of each, and the average number, by group.

    Args:
        df: The descriptive sample.

    Returns:
        One row per EFFECT_ROWS row and group: block, row_type, variable, item, group, n, k,
        n_missing, value, unit and diff_vs_current (the group's value minus current
        users', in percentage points or items).
    """
    rows = []
    for block, row_type, variable, item in EFFECT_ROWS:
        unit = "count" if row_type == "average" else "pct"
        current = share(df, group_masks(df, ["current"])["current"], variable, unit)[
            "value"
        ]
        for g, m in group_masks(df, GROUPS).items():
            s = share(df, m, variable, unit)
            rows.append(
                dict(
                    block=block,
                    row_type=row_type,
                    variable=variable,
                    item=item,
                    group=g,
                    n=s["n"],
                    k=s["k"],
                    n_missing=s["n_missing"],
                    value=s["value"],
                    unit=unit,
                    diff_vs_current=s["value"] - current,
                )
            )
    return pd.DataFrame(rows)


def measures(df):
    """The five lapsed-vs-current measures by group, with the tests.

    Args:
        df: The descriptive sample.

    Returns:
        One row per measure and group: measure, group, n, k, n_missing, share_pct, and
        vs_current_p, vs_current_q, vs_light_p and vs_light_q (BH across the measures).
    """
    tests = pd.DataFrame(index=MEASURES)
    for comparison in COMPARISONS:
        tests[f"vs_{comparison}_p"] = [vs_lapsed(df, m, comparison) for m in MEASURES]
        tests[f"vs_{comparison}_q"] = bh(tests[f"vs_{comparison}_p"])
    rows = []
    for measure in MEASURES:
        for g, m in group_masks(df, GROUPS).items():
            s = share(df, m, measure)
            rows.append(
                dict(
                    measure=measure,
                    group=g,
                    n=s["n"],
                    k=s["k"],
                    n_missing=s["n_missing"],
                    share_pct=s["value"],
                    **tests.loc[measure].to_dict(),
                )
            )
    return pd.DataFrame(rows)


def chatbots_tried(df):
    """The number of named chatbots tried and second-chatbot use, by group.

    Args:
        df: The descriptive sample.

    Returns:
        A DataFrame with, for each group, the distribution of the number tried (1-5,
        percent), its mean and the share that regularly uses a second chatbot.
    """
    rows = []
    for g, m in group_masks(df, GROUPS).items():
        tried = df.loc[m, "n_tried"].dropna()
        for k in range(1, 6):
            hit = tried == k
            rows.append(
                dict(
                    group=g,
                    measure="n_tried",
                    n_chatbots=k,
                    n=len(tried),
                    k=int(hit.sum()),
                    value=hit.mean() * 100,
                    unit="pct",
                )
            )
        rows.append(
            dict(
                group=g,
                measure="avg_tried",
                n_chatbots=None,
                n=len(tried),
                k=int(tried.sum()),
                value=tried.mean(),
                unit="count",
            )
        )
        s = share(df, m, "second_chatbot")
        rows.append(
            dict(
                group=g,
                measure="second_chatbot",
                n_chatbots=None,
                n=s["n"],
                k=s["k"],
                n_missing=s["n_missing"],
                value=s["value"],
                unit="pct",
            )
        )
    return pd.DataFrame(rows).astype({"n_chatbots": "Int64"})


def chatbots_tried_tests(df):
    """The tests of the number tried (Mann-Whitney) and second-chatbot use (Fisher's exact).

    Args:
        df: The descriptive sample.

    Returns:
        One row per comparison (current, light): comparison, tried_p, second_p, tried_q
        and second_q (BH across the two).
    """
    rows = []
    for comparison in COMPARISONS:
        p_tried = vs_lapsed(df, "n_tried", comparison, test="rank")
        p_second = vs_lapsed(df, "second_chatbot", comparison)
        q = bh([p_tried, p_second])
        rows.append(
            dict(
                comparison=comparison,
                tried_p=p_tried,
                second_p=p_second,
                tried_q=q[0],
                second_q=q[1],
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/lapsed_users/numbers_group_comparisons.csv;
# aibenefits/report/latex_macros/lapsed_users.py formats them as LaTeX macros. Nothing else in this
# file reads them.
def quoted_numbers(df, measures_table):
    """The numbers the text quotes that are not a cell of a results CSV.

    Args:
        df: The recoded descriptive sample, with group_variables().
        measures_table: measures().

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []

    # --- Tenure of lapsed users (descriptive sample, valid answers)
    six_months = is_option(
        df, "USE_DURATION", [3, 4, 5]
    )  # 6-12 months, 1-2 years, more than 2 years
    rows.append(
        (
            "lapsed_tenure_six_months_pct",
            100 * six_months[df["lapsed"] == 1].mean(),
            "lapsed users who had used chatbots for 6 months or more (%)",
        )
    )

    # --- The five measures: how many differ, lapsed vs current and vs light current users
    tests = measures_table.drop_duplicates("measure")
    rows.append(("measures_n", len(tests), "measures compared (views and narrowness)"))
    for comparison in COMPARISONS:
        rows.append(
            (
                f"measures_vs_{comparison}_significant_n",
                int((tests[f"vs_{comparison}_q"] < 0.05).sum()),
                f"of which lapsed and {comparison} users differ (BH q below 0.05)",
            )
        )
    return numbers_table(rows)


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    """The command-line options.

    Args:
        argv: The arguments (default: sys.argv).

    Returns:
        The parsed options: descriptive_sample and out_dir.
    """
    p = argparse.ArgumentParser(
        description="Lapsed users vs current and light current users: shares by group "
        "and tests."
    )
    p.add_argument(
        "--descriptive-sample",
        type=Path,
        default=PROCESSED / "core_sample_with_lapsed.csv",
        help="sample of the descriptive statistics (default: %(default)s)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS,
        help="outputs folder; results/lapsed_users/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Compare the groups and write the tables.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "lapsed_users"
    df = recode(
        pd.read_csv(
            args.descriptive_sample, low_memory=False, float_precision="round_trip"
        )
    )
    df = group_variables(df)
    tables = {
        "group_sizes": ("Group sizes", group_sizes(df)),
        "group_profile": ("Profile: demographics and breadth of use", profile(df)),
        "group_benefits_harms": ("Benefits and negative effects", benefits_harms(df)),
        "group_measures": ("Lapsed vs current measures", measures(df)),
        "group_chatbots_tried": (
            "Chatbots tried and second chatbot",
            chatbots_tried(df),
        ),
        "chatbots_tried_tests": ("Chatbots-tried tests", chatbots_tried_tests(df)),
    }

    results.mkdir(parents=True, exist_ok=True)
    for name, (_, table) in tables.items():
        table.to_csv(results / f"{name}.csv", index=False)
    numbers = quoted_numbers(df, tables["group_measures"][1])
    numbers.to_csv(results / "numbers_group_comparisons.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    for title, table in tables.values():
        print(f"\n=== {title} ===")
        print(table.round(4).to_string(index=False))
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
