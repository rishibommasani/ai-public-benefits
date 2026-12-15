"""Benefits and harms: do lapsed users report fewer benefits or different harms?

Benefit gap: does narrower use account for it?

For each of the 8 benefit items and 11 harm items (plus "any benefit"):
  raw:      Fisher's exact, lapsed vs current
  Model 1:  item ~ lapsed + demographics                       (BH within this family)
  Model 2:  item ~ lapsed + demographics + breadth of use      (benefit gap: BH within the benefits;
                                                                the harms' Model 2 p is nominal)
            breadth = number of personal-use domains (0-10), number of chatbots tried (0-5), work use (0/1)

Counts (n benefits, n harms): Mann-Whitney raw; OLS (HC3, t) for the adjusted difference in means.
Separation follows the shared rule (utils/stats.py): a control level in which an item is never (or always)
reported has no finite coefficient for that item; those respondents are set aside for that item's models and
listed in the note column. An item with fewer than 5 events or non-events in either group (min_cell, the smaller
of Model 1's and Model 2's) is flagged in the is_sparse column; its estimates are still reported.

The shares, means and raw tests use the descriptive sample (core_sample_with_lapsed.csv; a respondent whose
effects answer fails a quality check is left out of that question's items, and counted in n_missing); the models
and the is_sparse flag use the complete cases of the model sample (lapsed_sample.csv).

Outputs (under --out-dir, in results/lapsed_users/): benefits_harms_items.csv,
benefits_harms_counts.csv, and numbers_benefits_harms.csv (numbers the text quotes that no other
CSV holds: the quoted_numbers section), which aibenefits/report/latex_macros/lapsed_users.py writes as
LaTeX macros.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aibenefits.analysis.lapsed_users.data import (
    BENEFIT_COLS,
    HARM_COLS,
    complete_case,
    recode,
)
from aibenefits.analysis.utils.recode import DEMOGRAPHICS, wording
from aibenefits.analysis.utils.results import (
    ESTIMATE_KEYS,
    numbers_table,
    prefixed,
    set_aside_note,
    term_estimate,
)
from aibenefits.analysis.utils.stats import (
    MIN_CELL,
    add_q,
    bh,
    fit_nested,
    group_comparison,
)
from aibenefits.config import OUTPUTS, PROCESSED

MODEL_1 = ["lapsed", *DEMOGRAPHICS]
MODEL_2 = [*MODEL_1, "n_domains", "n_tried", "work_use"]  # + breadth
SPECIFICATIONS = {"m1": MODEL_1, "m2": MODEL_2}
ITEMS = (
    [("any_benefit", "Any benefit", "benefit")]
    + [(col, wording(col), "benefit") for col in BENEFIT_COLS]
    + [(col, wording(col), "harm") for col in HARM_COLS]
)
COUNTS = [
    ("n_benefits", "Number of benefits (0-8)"),
    ("n_harms", "Number of harms (0-11)"),
]


# ---------------------------------------------------------------- comparisons
def item_comparison(d, cc, column, kind):
    """Lapsed vs current users on one item: the raw test and the lapsed estimate of Models 1 and 2.

    Args:
        d: The descriptive sample: the shares or means and the raw test.
        cc: The complete cases of the model sample: the models.
        column: The item's column.
        kind: "logit" (a 0/1 item: shares, Fisher's exact test) or "ols" (a count: means,
            the Mann-Whitney test).

    Returns:
        (row, set_aside): the row (the group_comparison columns with the test's p as
        raw_p; m1_ and m2_ estimate, se, ci_lo, ci_hi, p and n; for a logit, min_cell, the
        smaller of the two models', is_sparse and note), and {model: its levels set aside
        for separation}.
    """
    lapsed = d["lapsed"] == 1
    row = group_comparison(
        d.loc[lapsed, column],
        d.loc[~lapsed, column],
        ("lapsed", "current"),
        test="fisher" if kind == "logit" else "rank",
    )
    row["raw_p"] = row.pop("p")
    fits = fit_nested(kind, cc[column], cc, SPECIFICATIONS, report=["lapsed"])
    estimates = {
        name: term_estimate(fit, "lapsed", set_aside)
        for name, (fit, set_aside) in fits.items()
    }
    for name, (fit, _) in fits.items():
        row.update(prefixed(estimates[name], name, ESTIMATE_KEYS))
        row[f"{name}_n"] = int(fit.nobs)
    set_aside = {name: fit_set_aside for name, (_, fit_set_aside) in fits.items()}
    if kind == "logit":
        cell = min(estimate["min_cell"] for estimate in estimates.values())
        row.update(
            min_cell=cell,
            is_sparse=cell < MIN_CELL,
            note=set_aside_note(set_aside["m1"] + set_aside["m2"], estimates.values()),
        )
    return row, set_aside


def items_table(d, cc):
    """The benefit and harm items, lapsed vs current users.

    Args:
        d: The descriptive sample.
        cc: The complete cases of the model sample.

    Returns:
        (the table: one row per item, indexed by its column: item and kind, then
        item_comparison's columns, raw_q and m1_q (BH across the items), m2_q (BH within the
        benefits; the benefit gap) and pct_gap_explained (the share of the log-odds gap that
        breadth accounts for); {column: item_comparison's set_aside}).
    """
    rows, set_aside = [], {}
    for column, label, kind in ITEMS:
        row, set_aside[column] = item_comparison(d, cc, column, "logit")
        rows.append({"item": label, "kind": kind, **row})
    table = pd.DataFrame(rows, index=[column for column, _, _ in ITEMS])
    table = add_q(add_q(table, "raw_p", name="raw_q"), "m1_p", name="m1_q")
    table["m2_q"] = bh(table["m2_p"].where(table["kind"] == "benefit"))
    table["pct_gap_explained"] = (
        1 - np.log(table["m2_estimate"]) / np.log(table["m1_estimate"])
    ) * 100
    return table, set_aside


def counts_table(d, cc):
    """The numbers of benefits and harms, lapsed vs current users.

    Args:
        d: The descriptive sample.
        cc: The complete cases of the model sample.

    Returns:
        One row per count, indexed by its column: item, then item_comparison's columns,
        raw_q and m1_q (BH across the two counts), m2_q (the number of benefits only; the
        benefit gap) and pct_gap_explained (the share of the difference that breadth
        accounts for).
    """
    rows = [
        {"item": label, **item_comparison(d, cc, column, "ols")[0]}
        for column, label in COUNTS
    ]
    table = pd.DataFrame(rows, index=[column for column, _ in COUNTS])
    table = add_q(add_q(table, "raw_p", name="raw_q"), "m1_p", name="m1_q")
    table["m2_q"] = bh(table["m2_p"].where(table.index == "n_benefits"))
    table["pct_gap_explained"] = (1 - table["m2_estimate"] / table["m1_estimate"]) * 100
    return table


def run(d, s):
    """The benefits-and-harms and benefit-gap tables.

    Args:
        d: The recoded descriptive sample (or a subset of it), with `lapsed` 1/0: the
            shares, means and raw tests.
        s: The recoded model sample (or the matching subset): the models.

    Returns:
        A dict: cc (complete cases of s, Models 1 and 2 on the same rows), n_dropped, items
        and dropped (items_table), and counts (counts_table).
    """
    cc, n_dropped = complete_case(s, extra=MODEL_2[len(MODEL_1) :])
    items, dropped = items_table(d, cc)
    return dict(
        cc=cc,
        n_dropped=n_dropped,
        items=items,
        counts=counts_table(d, cc),
        dropped=dropped,
    )


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/lapsed_users/numbers_benefits_harms.csv; aibenefits/report/latex_macros/lapsed_users.py
# formats them as LaTeX macros. Nothing else in this file reads them.
def quoted_numbers(items):
    """The numbers the text quotes that are not a cell of a results CSV.

    Shares and respondent counts are on the descriptive sample (valid effects answers); the
    q-values are those of benefits_harms_items.

    Args:
        items: items_table().

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    benefits = items[(items["kind"] == "benefit") & (items["item"] != "Any benefit")]
    harms = items[items["kind"] == "harm"]
    any_benefit = items[items["item"] == "Any benefit"].iloc[0]

    # --- Respondents with valid effects answers (descriptive sample)
    for name, row in [("positive", any_benefit), ("negative", harms.iloc[0])]:
        rows.append(
            (
                f"{name}_effects_respondents_n",
                int(row["lapsed_n"] + row["current_n"]),
                f"respondents with a valid {name}-effects answer, lapsed and current",
            )
        )

    # --- Benefits
    rows.append(
        (
            "no_benefit_lapsed_pct",
            100 - any_benefit["lapsed_pct"],
            "lapsed users reporting no positive effect (%)",
        )
    )
    rows.append(
        (
            "benefit_items_max_raw_q",
            benefits["raw_q"].max(),
            "highest raw (Fisher) BH q over the 8 positive effects, lapsed vs current",
        )
    )
    rows.append(
        (
            "benefit_items_max_m1_q",
            benefits["m1_q"].max(),
            "highest Model 1 (demographics) BH q over the 8 positive effects",
        )
    )

    # --- Negative effects
    rows.append(
        (
            "harms_differ_n",
            int(((harms["raw_q"] < 0.05) & (harms["m1_q"] < 0.05)).sum()),
            "negative effects with raw and Model 1 q below 0.05",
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
        description="Benefits and harms of lapsed vs current users, and whether narrower "
        "use explains the gap."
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
    """Compare the benefits and harms of lapsed and current users and write the tables.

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
    cc, items, counts = res["cc"], res["items"], res["counts"]

    results.mkdir(parents=True, exist_ok=True)
    items.to_csv(results / "benefits_harms_items.csv", index_label="variable")
    counts.to_csv(results / "benefits_harms_counts.csv", index_label="variable")
    numbers = quoted_numbers(items)
    numbers.to_csv(results / "numbers_benefits_harms.csv", index=False)

    print(
        f"Descriptive n = {len(d)} (lapsed = {int(d['lapsed'].sum())}); models: complete-case n = {len(cc)} "
        f"of {len(s)} (dropped {res['n_dropped']}; lapsed = {int(cc['lapsed'].sum())})\n"
    )
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:.3f}".format)
    print("=== Benefits and harms: per-item results (lapsed vs current) ===")
    print(
        items[
            [
                "item",
                "kind",
                "lapsed_pct",
                "current_pct",
                "raw_q",
                "m1_estimate",
                "m1_ci_lo",
                "m1_ci_hi",
                "m1_q",
                "m2_estimate",
                "m2_ci_lo",
                "m2_ci_hi",
                "m2_q",
                "pct_gap_explained",
                "note",
            ]
        ].to_string(index=False)
    )
    print("\n=== Counts ===")
    for _, r in counts.iterrows():
        print(
            f"{r['item']}: lapsed mean {r['lapsed_mean']:.2f} vs current {r['current_mean']:.2f}, "
            f"Mann-Whitney p = {r['raw_p']:.4f}"
        )
        print(
            f"   adjusted diff (demographics):          {r['m1_estimate']:+.2f} "
            f"[{r['m1_ci_lo']:+.2f}, {r['m1_ci_hi']:+.2f}], p = {r['m1_p']:.4f}"
        )
        print(
            f"   adjusted diff (demographics+breadth):  {r['m2_estimate']:+.2f} "
            f"[{r['m2_ci_lo']:+.2f}, {r['m2_ci_hi']:+.2f}], p = {r['m2_p']:.4f}"
        )
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
