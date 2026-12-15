"""Sentiment: do lapsed users hold more negative views of chatbots?

Items: chatbot use currently positive / currently negative / expected positive in 3 years.
  raw:       Fisher's exact; also Mann-Whitney on the full 5-point scale
  Model 1:   item ~ lapsed + demographics
  Model 2:   item ~ lapsed + demographics + breadth + n_benefits (does experience account for views?)
BH within the sentiment family, separately for each test (Fisher, Mann-Whitney, Model 1, Model 2).
Separation follows the shared rule (utils/stats.py): separated control levels are set aside and noted, and an item
with fewer than 5 events or non-events in either group is flagged sparse.

The shares and raw tests use the descriptive sample (core_sample_with_lapsed.csv); the models use the
complete cases of the model sample (lapsed_sample.csv).

Outputs (under --out-dir, in results/lapsed_users/): sentiment.csv.
"""

import argparse
from pathlib import Path

import pandas as pd

from aibenefits.analysis.lapsed_users.data import complete_case, recode
from aibenefits.analysis.utils.recode import DEMOGRAPHICS
from aibenefits.analysis.utils.results import (
    ESTIMATE_KEYS,
    estimate_text,
    prefixed,
    set_aside_note,
    term_estimate,
)
from aibenefits.analysis.utils.stats import (
    MIN_CELL,
    add_q,
    fit_nested,
    group_comparison,
)
from aibenefits.config import OUTPUTS, PROCESSED

MODEL_1 = ["lapsed", *DEMOGRAPHICS]
MODEL_2 = [
    *MODEL_1,
    "n_domains",
    "n_tried",
    "work_use",
    "n_benefits",
]  # + breadth and number of benefits
SPECIFICATIONS = {"m1": MODEL_1, "m2": MODEL_2}
# (column, label, the 5-point scale column it is cut from: current or future impact)
ITEMS = [
    ("positive_now", "Chatbot use is currently positive for them", "current"),
    ("negative_now", "Chatbot use is currently negative for them", "current"),
    ("positive_future", "Expects chatbots to be positive over next 3 years", "future"),
]


# ---------------------------------------------------------------- comparisons
def item_comparison(d, cc, column, scale):
    """Lapsed vs current users on one view: the raw tests and the lapsed aOR of Models 1 and 2.

    Args:
        d: The descriptive sample: the shares and the raw tests.
        cc: The complete cases of the model sample: the models.
        column: The view's 0/1 column.
        scale: The 5-point scale it is cut from.

    Returns:
        (row, set_aside): the row (the group_comparison columns with Fisher's p as raw_p,
        scale_p, the Mann-Whitney test on the scale; m1_ and m2_ estimate, se, ci_lo, ci_hi,
        p, n and text; min_cell, the smaller of the two models', is_sparse and note), and
        {model: its levels set aside for separation}.
    """
    lapsed = d["lapsed"] == 1
    row = group_comparison(
        d.loc[lapsed, column], d.loc[~lapsed, column], ("lapsed", "current")
    )
    row["raw_p"] = row.pop("p")
    row["scale_p"] = group_comparison(
        d.loc[lapsed, scale], d.loc[~lapsed, scale], test="rank"
    )["p"]
    fits = fit_nested("logit", cc[column], cc, SPECIFICATIONS, report=["lapsed"])
    estimates = {
        name: term_estimate(fit, "lapsed", set_aside)
        for name, (fit, set_aside) in fits.items()
    }
    for name, (fit, _) in fits.items():
        row.update(prefixed(estimates[name], name, ESTIMATE_KEYS))
        row[f"{name}_n"] = int(fit.nobs)
        row[f"{name}_text"] = estimate_text(estimates[name])
    set_aside = {name: fit_set_aside for name, (_, fit_set_aside) in fits.items()}
    cell = min(estimate["min_cell"] for estimate in estimates.values())
    row.update(
        min_cell=cell,
        is_sparse=cell < MIN_CELL,
        note=set_aside_note(set_aside["m1"] + set_aside["m2"], estimates.values()),
    )
    return row, set_aside


def run(d, s):
    """The sentiment table.

    Args:
        d: The recoded descriptive sample (or a subset of it), with `lapsed` 1/0: the
            shares and raw tests.
        s: The recoded model sample (or the matching subset): the models.

    Returns:
        A dict: sentiment (one row per item, indexed by its column: item, then
        item_comparison's columns, with raw_q, scale_q, m1_q and m2_q, BH across the items
        for each test) and dropped ({item column: item_comparison's set_aside}).
    """
    cc, _ = complete_case(
        s, extra=MODEL_2[len(MODEL_1) :]
    )  # Models 1 and 2 on the same rows
    rows, dropped = [], {}
    for column, label, scale in ITEMS:
        row, dropped[column] = item_comparison(d, cc, column, scale)
        rows.append({"item": label, **row})
    table = pd.DataFrame(rows, index=[column for column, _, _ in ITEMS])
    for test in ["raw", "scale", "m1", "m2"]:
        table = add_q(table, f"{test}_p", name=f"{test}_q")
    return dict(sentiment=table, dropped=dropped)


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    """The command-line options.

    Args:
        argv: The arguments (default: sys.argv).

    Returns:
        The parsed options: descriptive_sample, sample and out_dir.
    """
    p = argparse.ArgumentParser(
        description="Views of chatbots of lapsed vs current users."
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
    """Compare the views of lapsed and current users and write the table.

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
    sentiment = run(d, s)["sentiment"]

    results.mkdir(parents=True, exist_ok=True)
    sentiment.to_csv(results / "sentiment.csv", index_label="variable")

    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:.3f}".format)
    print("=== Sentiment ===")
    print(
        sentiment[
            [
                "item",
                "lapsed_pct",
                "current_pct",
                "raw_q",
                "scale_q",
                "m1_text",
                "m1_q",
                "m2_text",
                "m2_q",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
