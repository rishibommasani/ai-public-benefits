"""Which positive and negative effects do current users report, and how many US adults do
the positive shares correspond to?

1. Positive effects: the share reporting each of the eight effects, with 95% Wilson
   intervals
2. Negative effects: the share reporting each of the eleven effects, and "at least one
   negative effect", with 95% Wilson intervals
3. National scale of the positive effects: each share (and "at least one positive
   effect") times the number of US adult chatbot users
4. National scale of usefulness: the share using each household activity and rating it
   very or extremely useful (and "for at least one activity"), times the same number

Every share is over the valid answers (the shared rule, utils/recode.py): a blank effects
answer, or "None of these" ticked together with an effect, leaves the denominator and is
counted in n_missing (1, 2); a blank usefulness rating leaves its activity's denominator
(4). The national figures (3, 4) apply these unweighted shares to
US_ADULTS_M x CHATBOT_USE_RATE (utils/population.py).

Reads --sample (default core_sample.csv). Writes CSVs to <out-dir>/results/adoption_benefits/:
positive_effects, negative_effects, national_positive_effects and
national_activity_usefulness, and numbers_effects, the numbers the text quotes that no
other CSV holds (the quoted_numbers section: the number of effects, saving resources, who
pays, the global estimate), which aibenefits/report/latex_macros/adoption_benefits.py writes as
LaTeX macros.

Run it from the repo root with:

    uv run python -m aibenefits.analysis.adoption_benefits.run_effects [--sample PATH] [--out-dir DIR]
"""

import argparse
from pathlib import Path

import pandas as pd

from aibenefits.analysis.adoption_benefits.data import (
    DOMAIN_NUMBER,
    VERY_USEFUL_COLS,
    activity_order,
    recode,
)
from aibenefits.analysis.utils.population import (
    CHATBOT_USE_RATE,
    US_ADULTS_M,
    US_USERS_M,
)
from aibenefits.analysis.utils.recode import (
    BENEFIT_INDICATORS,
    BENEFIT_KEYS,
    CHATBOT_KEYS,
    HARM_INDICATORS,
    HARM_KEYS,
    effect_flags,
    option_number,
    wording,
)
from aibenefits.analysis.utils.results import numbers_table, share_row
from aibenefits.analysis.utils.stats import wilson
from aibenefits.config import OUTPUTS, PROCESSED

GLOBAL_USERS_M = 1000  # global chatbot users, millions (a lower bound)
# The resource-saving positive effects
RESOURCE_INDICATORS = ["benefit_saved_time", "benefit_saved_money"]
# PAID_USE options: the respondent, an employer, friend/family or another entity pays; a free tier
PAID_BY_SOMEONE, FREE_TIER = [1, 2, 3, 4], 5
PAID_USE_ANSWERS = PAID_BY_SOMEONE + [
    FREE_TIER
]  # "N/A, I do not use this chatbot" is set aside
NO_PRICE = 1  # PRICE_MOST_USED_CHATBOT: "$0 per month"

ANY_EFFECT = "At least one positive effect"
ANY_NEGATIVE_EFFECT = "At least one negative effect"
ANY_VERY_USEFUL = "Very/extremely useful for at least one household activity"


# ---------------------------------------------------------------- shares
def national_row(k, n):
    """A share with its Wilson interval, and their US-scale equivalents.

    Args:
        k: The respondents with the trait.
        n: The respondents in the base.

    Returns:
        The share_row columns, then us_users_m and the share and its interval in millions
        of US adults (adults_m, lo_m, hi_m).
    """
    lo, hi = wilson(k, n)
    return {
        **share_row(k, n),
        "us_users_m": US_USERS_M,
        "adults_m": US_USERS_M * k / n,
        "lo_m": US_USERS_M * float(lo),
        "hi_m": US_USERS_M * float(hi),
    }


def valid_effects(df):
    """The positive effects of the respondents in the effects' denominator.

    Args:
        df: The recoded sample.

    Returns:
        effect_flags columns (benefit_<key>, no_benefits) of the respondents whose answer
        is valid (positive_effects_valid: answered, and "None of these" not ticked
        together with a positive effect).
    """
    effects = pd.DataFrame(effect_flags(df), index=df.index)
    return effects.loc[
        df["positive_effects_valid"], [*BENEFIT_INDICATORS, "no_benefits"]
    ]


def positive_effects(effects, row=share_row):
    """The eight effects, most reported first (ties in survey order).

    Args:
        effects: valid_effects().
        row: The function giving each share's columns (share_row or national_row).

    Returns:
        One row per effect: key, number, label and the row columns, each a share of the
        valid answers in effects.
    """
    rows = []
    for number, key in BENEFIT_KEYS.items():
        column = f"benefit_{key}"
        rows.append(
            {
                "key": key,
                "number": number,
                "label": wording(column),
                **row(effects[column].sum(), len(effects)),
            }
        )
    return pd.DataFrame(rows).sort_values("share_pct", ascending=False, kind="stable")


def valid_negative_effects(df):
    """The negative effects of the respondents in the negative effects' denominator.

    Args:
        df: The recoded sample.

    Returns:
        effect_flags columns (harm_<key>, no_harms) of the respondents whose answer is valid
        (negative_effects_valid: answered, and "None of these" not ticked together with a
        negative effect).
    """
    effects = pd.DataFrame(effect_flags(df), index=df.index)
    return effects.loc[df["negative_effects_valid"], [*HARM_INDICATORS, "no_harms"]]


def negative_effects(harms):
    """The share reporting at least one negative effect, then the eleven effects.

    Args:
        harms: valid_negative_effects().

    Returns:
        The summary row "at least one negative effect", then one row per effect, most
        reported first (ties in survey order): group, key, number, label and the share_row
        columns, each a share of the valid answers in harms.
    """
    k_any = (harms[HARM_INDICATORS].max(axis=1) == 1).sum()
    summary = pd.DataFrame(
        [
            {
                "group": "summary",
                "key": pd.NA,
                "number": pd.NA,
                "label": ANY_NEGATIVE_EFFECT,
                **share_row(k_any, len(harms)),
            }
        ]
    )
    rows = []
    for number, key in HARM_KEYS.items():
        column = f"harm_{key}"
        rows.append(
            {
                "group": "effect",
                "key": key,
                "number": number,
                "label": wording(column),
                **share_row(harms[column].sum(), len(harms)),
            }
        )
    rows = pd.DataFrame(rows).sort_values("share_pct", ascending=False, kind="stable")
    table = pd.concat([summary, rows], ignore_index=True)
    table["number"] = table["number"].astype("Int64")
    return table


def national_positive_effects(effects):
    """The national scale of the positive effects.

    Args:
        effects: valid_effects().

    Returns:
        The summary row "at least one positive effect", then the eight effects: group,
        key, number, label and the national_row columns.
    """
    k_any = (effects[BENEFIT_INDICATORS].max(axis=1) == 1).sum()
    summary = pd.DataFrame(
        [
            {
                "group": "summary",
                "key": pd.NA,
                "number": pd.NA,
                "label": ANY_EFFECT,
                **national_row(k_any, len(effects)),
            }
        ]
    )
    rows = positive_effects(effects, national_row).assign(group="effect")
    table = pd.concat([summary, rows], ignore_index=True)
    table["number"] = table["number"].astype("Int64")
    return table


def national_activity_usefulness(df):
    """The national scale of the activities used and rated very or extremely useful.

    Args:
        df: The recoded sample.

    Returns:
        The summary row "very/extremely useful for at least one activity", then each
        activity (most used first): group, key, number, label and the national_row
        columns, among the users who answered (a blank use or rating leaves the
        denominator).
    """
    any_very = (df[VERY_USEFUL_COLS] == 1).any(axis=1)
    known = any_very | df[VERY_USEFUL_COLS].notna().all(
        axis=1
    )  # one very useful, or every one rated
    rows = [
        {
            "group": "summary",
            "key": pd.NA,
            "number": pd.NA,
            "label": ANY_VERY_USEFUL,
            **national_row(any_very.sum(), known.sum()),
        }
    ]
    for key in activity_order(df):
        rows.append(
            {
                "group": "activity",
                "key": key,
                "number": DOMAIN_NUMBER[key],
                "label": wording(f"use_{key}"),
                **national_row(
                    df[f"very_useful_{key}"].sum(), df[f"very_useful_{key}"].count()
                ),
            }
        )
    table = pd.DataFrame(rows)
    table["number"] = table["number"].astype("Int64")
    return table


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/adoption_benefits/numbers_effects.csv;
# aibenefits/report/latex_macros/adoption_benefits.py formats them as LaTeX macros. Nothing else in
# this file reads them.
def most_used_paid_use(df):
    """Who pays for the most-used chatbot: its PAID_USE answer.

    Args:
        df: The recoded sample.

    Returns:
        The PAID_USE option number (1 the respondent, 2-4 an employer, friend or family, or
        another entity, 5 a free tier, 6 "N/A"), NaN for a most-used chatbot outside the five
        named ones (not asked) or a blank answer.
    """
    most_used = option_number(df, "MOST_USED_CHATBOT")
    answer = pd.Series(float("nan"), index=df.index)
    for number in CHATBOT_KEYS:
        answer = answer.where(
            most_used != number, option_number(df, f"PAID_USE_{number}")
        )
    return answer


def quoted_numbers(df, effects, tables):
    """The numbers the text quotes that are not a cell of a results CSV.

    All on the core sample, over the valid answers (the shared rule, utils/recode.py): the
    effects over the valid effects answers, who pays over the valid answers about the
    most-used chatbot.

    Args:
        df: The recoded core sample.
        effects: valid_effects(df).
        tables: The results tables of main(), by name.

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    count = effects[BENEFIT_INDICATORS].sum(axis=1)

    # --- Positive effects
    rows.append(("mean_effects", count.mean(), "mean number of positive effects"))
    rows.append(("median_effects", count.median(), "median number of positive effects"))
    resources = effects[RESOURCE_INDICATORS].max(axis=1) == 1
    beyond = (
        effects[[c for c in BENEFIT_INDICATORS if c not in RESOURCE_INDICATORS]].max(
            axis=1
        )
        == 1
    )
    rows.append(("resources_pct", 100 * resources.mean(), "saved time or money (%)"))
    rows.append(
        (
            "beyond_resources_pct",
            100 * beyond.mean(),
            "at least one positive effect besides saving time or money (%)",
        )
    )
    rows.append(
        ("resources_and_beyond_pct", 100 * (resources & beyond).mean(), "both (%)")
    )

    # --- Who pays
    paid_use = most_used_paid_use(df)
    answered = paid_use.isin(PAID_USE_ANSWERS)
    free = paid_use == FREE_TIER
    rows.append(
        (
            "free_tier_pct",
            100 * free[answered].mean(),
            "use a free tier of the most-used chatbot (% of valid answers about who pays for it)",
        )
    )
    saved_money = effects["benefit_saved_money"]
    free_effects, paid_effects = (
        free.reindex(effects.index),
        paid_use.reindex(effects.index).isin(PAID_BY_SOMEONE),
    )
    rows.append(
        (
            "free_tier_saved_money_pct",
            100 * saved_money[free_effects].mean(),
            "free-tier users who saved money (%)",
        )
    )
    rows.append(
        (
            "paid_saved_money_pct",
            100 * saved_money[paid_effects].mean(),
            "users whose most-used chatbot someone pays for who saved money (%)",
        )
    )
    rows.append(
        (
            "saved_money_gap_pp",
            100 * (saved_money[paid_effects].mean() - saved_money[free_effects].mean()),
            "paid minus free tier, saved money (percentage points)",
        )
    )
    price = option_number(df, "PRICE_MOST_USED_CHATBOT")
    non_payer = price == NO_PRICE
    rows.append(
        (
            "non_payer_pct",
            100 * non_payer[price.notna()].mean(),
            "pay $0 a month for the most-used chatbot (%)",
        )
    )
    priced = price.reindex(effects.index).notna()
    rows.append(
        (
            "non_payer_effects_share_pct",
            100
            * count[non_payer.reindex(effects.index) & priced].sum()
            / count[priced].sum(),
            "non-payers' share of all positive effects reported (%)",
        )
    )

    # --- National scale
    summary = tables["national_positive_effects"].set_index("label").loc[ANY_EFFECT]
    rows.append(
        (
            "global_users_any_effect_m",
            GLOBAL_USERS_M * summary["share_pct"] / 100,
            f"global chatbot users ({GLOBAL_USERS_M:,.0f} million, a lower bound) times the share "
            "reporting at least one positive effect (millions)",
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
        description="Positive and negative effects, and the national scale of positive effects "
        "and usefulness."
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
    """Tabulate the positive and negative effects and the national scale, and write the tables.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "adoption_benefits"
    df = recode(
        pd.read_csv(args.sample, low_memory=False, float_precision="round_trip")
    )
    effects = valid_effects(df)
    harms = valid_negative_effects(df)

    tables = {
        "positive_effects": positive_effects(effects).assign(
            n_missing=len(df) - len(effects)
        ),
        "negative_effects": negative_effects(harms).assign(
            n_missing=len(df) - len(harms)
        ),
        "national_positive_effects": national_positive_effects(effects),
        "national_activity_usefulness": national_activity_usefulness(df),
    }
    results.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(results / f"{name}.csv", index=False)
    numbers = quoted_numbers(df, effects, tables)
    numbers.to_csv(results / "numbers_effects.csv", index=False)

    print(f"Sample: {args.sample}")
    print(
        f"Respondents: {len(df):,}; with a valid positive-effects answer: {len(effects):,}; "
        f"with a valid negative-effects answer: {len(harms):,}"
    )
    print(f"Results: {results}")
    print("\n=== Negative effects ===")
    print(
        tables["negative_effects"][["label", "k", "n", "share_pct"]].to_string(
            index=False, float_format="{:.3f}".format
        )
    )
    print(
        f"\nUS adult chatbot users: {US_USERS_M:.1f}M ({US_ADULTS_M}M x {CHATBOT_USE_RATE})"
    )
    for name, title in [
        ("national_positive_effects", "National scale: positive effects"),
        ("national_activity_usefulness", "National scale: usefulness"),
    ]:
        print(f"\n=== {title} ===")
        print(
            tables[name][["label", "k", "n", "share_pct", "adults_m"]].to_string(
                index=False, float_format="{:.3f}".format
            )
        )
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
