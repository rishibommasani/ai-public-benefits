"""Breadth: did lapsed users use chatbots more narrowly?

Breadth measures: number of chatbots tried (0-5), tried 3+, tried only one, regularly uses a second
chatbot, number of personal-use domains (0-10), 3+ domains, no domain, work use, tenure 1+ year.
  raw:       Fisher's exact (binary) / Mann-Whitney (counts), lapsed vs current; BH within the breadth family
  adjusted:  logistic (binary, robust SEs) / OLS (counts, HC3 with t) with the demographic control block
             Separated control levels are set aside per item and noted, and a contrast with fewer than 5
             events or non-events in either group is flagged sparse (the shared rule, utils/stats.py).
Also: who-lapses model with prior experience added (lapsed ~ demographics + tenure + n_tried),
reported as aOR for the experience terms, to test whether prior experience predicts lapsing beyond
demographics;
and lapsed vs light current users on the binary measures, any benefit and positive views.

The shares, means and raw tests use the descriptive sample (core_sample_with_lapsed.csv); the adjusted
models use the complete cases of the model sample (lapsed_sample.csv).

Outputs (under --out-dir, in results/lapsed_users/): breadth.csv, breadth_who_lapses.csv,
breadth_vs_light.csv, and numbers_breadth.csv (numbers the text quotes that no other CSV holds: the
quoted_numbers section), which aibenefits/report/latex_macros/lapsed_users.py writes as LaTeX macros.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aibenefits.analysis.lapsed_users.data import complete_case, recode
from aibenefits.analysis.utils.recode import DEMOGRAPHICS
from aibenefits.analysis.utils.results import (
    ESTIMATE_KEYS,
    estimate_text,
    numbers_table,
    prefixed,
    set_aside_note,
    term_estimate,
)
from aibenefits.analysis.utils.stats import add_q, design, fit_model, group_comparison
from aibenefits.config import OUTPUTS, PROCESSED

MODEL = ["lapsed", *DEMOGRAPHICS]
BINARY = [
    ("tried_3plus", "Tried 3+ of the five named chatbots"),
    ("tried_one", "Tried only one chatbot"),
    ("second_chatbot", "Regularly uses a second chatbot"),
    ("domains_3plus", "3+ personal-use domains"),
    ("domains_none", "No personal-use domain selected"),
    ("work_use", "Uses chatbot for work"),
    ("tenure_1y", "Has used chatbots 1+ year"),
]
COUNTS = [
    ("n_tried", "Number of chatbots tried (0-5)"),
    ("n_domains", "Number of personal-use domains (0-10)"),
]
EXPERIENCE = [
    ("tenure_1y", "Tenure 1+ year (vs less)"),
    ("n_tried", "Each additional chatbot tried"),
]
LIGHT_EXTRA = [
    ("any_benefit", "Any benefit"),
    ("positive_now", "Chatbot use positive now"),
]


# ---------------------------------------------------------------- comparisons
def item_comparison(d, sample, column, kind, labels=("lapsed", "current")):
    """Lapsed users vs another group on one measure: the raw test and the adjusted lapsed estimate.

    Args:
        d: The descriptive sample, restricted to the two groups: the shares or means and
            the raw test.
        sample: The complete cases of the model sample, restricted the same way: the model.
        column: The measure's column.
        kind: "logit" (a 0/1 measure: shares, Fisher's exact test) or "ols" (a count:
            means, the Mann-Whitney test).
        labels: The names of the lapsed users and the other group.

    Returns:
        (row, set_aside): the row (the group_comparison columns with the test's p as
        raw_p; adj_ estimate, se, ci_lo, ci_hi, p, n and text; min_cell, is_sparse and
        note, NaN, False and "" for a count), and the model's levels set aside for
        separation.
    """
    lapsed = d["lapsed"] == 1
    row = group_comparison(
        d.loc[lapsed, column],
        d.loc[~lapsed, column],
        labels,
        test="fisher" if kind == "logit" else "rank",
    )
    row["raw_p"] = row.pop("p")
    y, X = design(sample[column], sample, MODEL)
    fit, set_aside = fit_model(kind, y, X, report=["lapsed"])
    estimate = term_estimate(fit, "lapsed", set_aside)
    row.update(prefixed(estimate, "adj", ESTIMATE_KEYS))
    row["adj_n"] = int(fit.nobs)
    if kind == "logit":
        row.update(
            adj_text=estimate_text(estimate),
            min_cell=estimate["min_cell"],
            is_sparse=estimate["is_sparse"],
            note=set_aside_note(set_aside, [estimate]),
        )
    else:
        row.update(
            adj_text=estimate_text(estimate, "diff", signed=True),
            min_cell=np.nan,
            is_sparse=False,
            note="",
        )
    return row, set_aside


def comparison_table(d, sample, measures, labels=("lapsed", "current")):
    """Lapsed users vs another group on each measure.

    Args:
        d: The descriptive sample, restricted to the two groups.
        sample: The complete cases of the model sample, restricted the same way.
        measures: (column, label, kind) triples (kind as in item_comparison).
        labels: The names of the lapsed users and the other group.

    Returns:
        (the table: one row per measure, indexed by its column, item then
        item_comparison's columns, raw_q and adj_q (BH across the measures);
        {column: the levels set aside for separation}).
    """
    rows, set_aside = [], {}
    for column, label, kind in measures:
        row, set_aside[column] = item_comparison(d, sample, column, kind, labels)
        rows.append({"item": label, **row})
    table = pd.DataFrame(rows, index=[column for column, _, _ in measures])
    return add_q(add_q(table, "raw_p", name="raw_q"), "adj_p", name="adj_q"), set_aside


# ---------------------------------------------------------------- who lapses, with experience
def experience_table(cc):
    """The who-lapses logit with prior experience (tenure, chatbots tried) added.

    Args:
        cc: The complete cases of the model sample.

    Returns:
        (the table: one row per EXPERIENCE term, indexed by it: term, label, the
        term_estimate columns (aOR) with the note of the levels set aside, n, q (BH across
        the two terms), pseudo_r2_demographics_only and pseudo_r2_with_experience; the
        demographics-only fit; the fit with experience).
    """
    y, X = design(cc["lapsed"], cc, DEMOGRAPHICS)
    fit_demographics, _ = fit_model("logit", y, X)
    y, X = design(cc["lapsed"], cc, [*DEMOGRAPHICS, "tenure_1y", "n_tried"])
    fit, set_aside = fit_model("logit", y, X)
    rows = []
    for term, label in EXPERIENCE:
        estimate = term_estimate(fit, term, set_aside)
        rows.append(
            {
                "term": term,
                "label": label,
                **estimate,
                "note": set_aside_note(set_aside, [estimate]),
                "n": int(fit.nobs),
            }
        )
    table = add_q(pd.DataFrame(rows, index=[term for term, _ in EXPERIENCE]))
    table["pseudo_r2_demographics_only"] = fit_demographics.prsquared
    table["pseudo_r2_with_experience"] = fit.prsquared
    return table, fit_demographics, fit


def run(d, s):
    """The breadth tables.

    Args:
        d: The recoded descriptive sample (or a subset of it), with `lapsed` 1/0 and
            `light_current`: the shares, means and raw tests.
        s: The recoded model sample (or the matching subset): the models.

    Returns:
        A dict: cc (complete cases of s), n_dropped, breadth (lapsed vs current,
        comparison_table), who_lapses, fit_demographics and fit_experience
        (experience_table), vs_light (lapsed vs light current users, comparison_table),
        and dropped and light_dropped ({column: levels set aside for separation}).
    """
    cc, n_dropped = complete_case(s)
    measures = [(c, label, "logit") for c, label in BINARY] + [
        (c, label, "ols") for c, label in COUNTS
    ]
    breadth, dropped = comparison_table(d, cc, measures)
    who_lapses, fit_demographics, fit_experience = experience_table(cc)
    light_d = d[(d["lapsed"] == 1) | (d["light_current"] == 1)]
    light_cc = cc[(cc["lapsed"] == 1) | (cc["light_current"] == 1)]
    vs_light, light_dropped = comparison_table(
        light_d,
        light_cc,
        [(c, label, "logit") for c, label in BINARY + LIGHT_EXTRA],
        labels=("lapsed", "light"),
    )
    return dict(
        cc=cc,
        n_dropped=n_dropped,
        breadth=breadth,
        who_lapses=who_lapses,
        fit_demographics=fit_demographics,
        fit_experience=fit_experience,
        vs_light=vs_light,
        dropped=dropped,
        light_dropped=light_dropped,
    )


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/lapsed_users/numbers_breadth.csv; aibenefits/report/latex_macros/lapsed_users.py
# formats them as LaTeX macros. Nothing else in this file reads them.
def quoted_numbers(s, breadth):
    """The numbers the text quotes that are not a cell of a results CSV.

    Args:
        s: The recoded model sample.
        breadth: run()'s breadth table (lapsed vs current).

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []

    # --- Light current users in the model sample (the descriptive count is in group_sizes.csv)
    rows.append(
        (
            "light_regression_n",
            int((s["light_current"] == 1).sum()),
            "light current users in the lapsed regression sample",
        )
    )

    # --- Breadth: the largest q over every measure, lapsed vs current
    rows.append(
        (
            "breadth_max_raw_q",
            breadth["raw_q"].max(),
            "highest raw BH q over the breadth measures",
        )
    )
    rows.append(
        (
            "breadth_max_adj_q",
            breadth["adj_q"].max(),
            "highest adjusted BH q over the breadth measures",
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
        description="Breadth of use of lapsed vs current and light current users."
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
    """Compare the breadth of use of lapsed, current and light current users and write the tables.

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
    breadth, who_lapses, vs_light = res["breadth"], res["who_lapses"], res["vs_light"]

    results.mkdir(parents=True, exist_ok=True)
    breadth.to_csv(results / "breadth.csv", index_label="variable")
    who_lapses.to_csv(results / "breadth_who_lapses.csv", index=False)
    vs_light.to_csv(results / "breadth_vs_light.csv", index_label="variable")
    numbers = quoted_numbers(s, breadth)
    numbers.to_csv(results / "numbers_breadth.csv", index=False)

    print(
        f"Descriptive n = {len(d)}; models: complete-case n = {len(res['cc'])} of {len(s)} "
        f"(dropped {res['n_dropped']})\n"
    )
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", "{:.3f}".format)
    print("=== Breadth of use (percent for binary, mean for counts) ===")
    print(
        breadth[
            [
                "item",
                "lapsed_pct",
                "current_pct",
                "lapsed_mean",
                "current_mean",
                "raw_q",
                "adj_text",
                "adj_q",
                "note",
            ]
        ].to_string(index=False)
    )
    print("\n=== Who lapses: demographics + prior experience ===")
    for _, w in who_lapses.iterrows():
        print(
            f"{w['label']:32s} aOR = {w['estimate']:.2f} [{w['ci_lo']:.2f}, {w['ci_hi']:.2f}], p = {w['p']:.4f}"
        )
    print(
        f"McFadden pseudo-R2: demographics only = {res['fit_demographics'].prsquared:.3f}; "
        f"+ experience = {res['fit_experience'].prsquared:.3f}"
    )
    print("\n=== Lapsed vs LIGHT current users only ===")
    print(
        vs_light[
            ["item", "lapsed_pct", "light_pct", "raw_q", "adj_text", "adj_q", "note"]
        ].to_string(index=False)
    )
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
