"""Robustness: the lapsed-users analyses re-run with the consistent lapsed subgroup.

Re-runs who lapses (the raw tests and the joint Wald tests), benefits and harms, breadth and
sentiment with the CONSISTENT lapsed subgroup in place of all lapsed users, and compares the
two side by side. The group comparisons and the predictors-of-lapsing marginal effects are
not re-run.

Consistent lapsed = lapsed users who also gave the lowest answer on BOTH present-tense usage questions:
    USE_FREQUENCY == "Less than once a month"  AND  USE_TIME_WEEK == "Less than 15 minutes".
The other lapsed users (who, e.g., report weekly use) are EXCLUDED from the consistent run, so the comparison is
consistent lapsed vs the same current users.

As in the main scripts, the shares, means and raw tests use the descriptive sample (core_sample_with_lapsed.csv)
and the models use the model sample (lapsed_sample.csv); the consistent run takes the same subgroup out of each.
Everything else is identical to the main scripts: same controls, reference levels, standard errors, complete-case,
BH within each analysis family, the shared separation rule (utils/stats.py: separated levels set aside, sparse
contrasts flagged), same breadth measures.

Outputs (under --out-dir, in results/lapsed_users/): consistent_vs_all.md and .csv, and
numbers_consistent_lapsed.csv (numbers the text quotes that no other CSV holds: the quoted_numbers
section), which aibenefits/report/latex_macros/lapsed_users.py writes as LaTeX macros.

Flags in the comparison:
  SIG   significance status (q < 0.05) differs between the two runs
  DIR   point estimate on opposite sides of the null (aOR vs 1, difference vs 0)
  MAG   aOR differs by more than a factor of 1.5 (|log ratio| > log 1.5), or a mean/difference by > 25%, or a % by > 10 points
  NE    not estimable in one run only
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aibenefits.analysis.lapsed_users import (
    run_benefits_harms,
    run_breadth,
    run_sentiment,
    run_who_lapses,
)
from aibenefits.analysis.lapsed_users.data import complete_case, recode
from aibenefits.analysis.utils.recode import DEMOGRAPHIC_LABELS, is_option
from aibenefits.analysis.utils.results import numbers_table, set_aside_note
from aibenefits.config import OUTPUTS, PROCESSED

# The items of each analysis, {column: label}, as the analysis scripts label them
# (benefits and harms, then "any benefit", as in the comparison's row order)
ITEM_LABELS = {
    col: label
    for col, label, _ in run_benefits_harms.ITEMS[1:] + run_benefits_harms.ITEMS[:1]
}
COUNT_LABELS = dict(run_benefits_harms.COUNTS)
BREADTH_LABELS = dict(run_breadth.BINARY)
BREADTH_COUNT_LABELS = dict(run_breadth.COUNTS)
LIGHT_LABELS = dict(run_breadth.BINARY + run_breadth.LIGHT_EXTRA)
SENTIMENT_LABELS = {col: label for col, label, _ in run_sentiment.ITEMS}
RAW_LABELS = dict(run_who_lapses.RAW_ITEMS)
PREDICTOR_LABELS = {
    variable: DEMOGRAPHIC_LABELS[variable]
    for variable in run_who_lapses.PREDICTORS + run_who_lapses.BINARY_PREDICTORS
}
# The main comparisons the text sums up (the rows of tab_consistent_lapsed): (analysis, stat of
# the estimate), an odds ratio or an adjusted difference
MAIN_COMPARISONS = [
    ("benefits and harms", "Any benefit | aOR"),
    ("benefits and harms counts", "Number of benefits (0-8) | adj diff"),
    ("benefits and harms counts", "Number of harms (0-11) | adj diff"),
    ("benefits and harms", "Spent more time than I intended using it | aOR"),
    ("benefits and harms", "Felt worse about myself after interacting with it | aOR"),
    ("breadth", "Regularly uses a second chatbot | aOR"),
    ("breadth", "3+ personal-use domains | aOR"),
    ("breadth", "Uses chatbot for work | aOR"),
    ("breadth", "Has used chatbots 1+ year | aOR"),
    ("sentiment", "Chatbot use is currently positive for them | aOR M1"),
    ("sentiment", "Expects chatbots to be positive over next 3 years | aOR M1"),
]
# The statistics that are p- or q-values, by the end of their name
P_STATS = (
    "| q",
    "| q raw",
    "| q adj",
    "| q M1",
    "| q M2",
    "| p adj",
    "| p raw (MW)",
    "| p M2",
)


# ---------------------------------------------------------------- statistics
def sample_statistics(d, s):
    """The group sizes.

    Args:
        d: The descriptive sample of the run.
        s: The model sample of the run.

    Returns:
        A list of (analysis, stat, value) triples.
    """
    cc, _ = complete_case(s)
    return [
        ("sample", "n lapsed", d["lapsed"].sum()),
        ("sample", "n current", (d["lapsed"] == 0).sum()),
        ("sample", "complete-case n", len(cc)),
        ("sample", "complete-case lapsed", cc["lapsed"].sum()),
    ]


def who_lapses_statistics(who):
    """The who-lapses statistics.

    Args:
        who: run_who_lapses.run().

    Returns:
        A list of (analysis, stat, value) triples.
    """
    out = []
    for key, lab in RAW_LABELS.items():
        r = who["raw"].loc[key]
        out += [
            ("who lapses raw", f"{lab} | lapsed %", r.lapsed_pct),
            ("who lapses raw", f"{lab} | current %", r.current_pct),
            ("who lapses raw", f"{lab} | q", r.q),
        ]
    for key, lab in PREDICTOR_LABELS.items():
        r = who["joint"].loc[key]
        if key not in run_who_lapses.BINARY_PREDICTORS and not np.isnan(r.statistic):
            out.append(("who lapses adj", f"{lab} | Wald chi2", r.statistic))
        out.append(("who lapses adj", f"{lab} | q", r.q))
    levels = who["levels"].set_index("term")
    for term, lab in [
        ("age=45-54", "45-54 vs 18-34"),
        ("party=Republican", "Republican vs Democrat"),
    ]:
        out += [
            ("who lapses adj", f"{lab} | aOR", levels.loc[term, "estimate"]),
            ("who lapses adj", f"{lab} | p (nominal)", levels.loc[term, "p"]),
        ]
    out.append(("who lapses adj", "pseudo-R2", who["fit"].prsquared))
    return out


def benefits_harms_statistics(benefits_harms):
    """The benefits-and-harms and benefit-gap statistics.

    Args:
        benefits_harms: run_benefits_harms.run().

    Returns:
        A list of (analysis, stat, value) triples; the benefit gap is Model 2, whose BH
        family is the benefits.
    """
    items, counts = benefits_harms["items"], benefits_harms["counts"]
    out = []
    for col, lab in ITEM_LABELS.items():
        r = items.loc[col]
        out += [
            ("benefits and harms", f"{lab} | lapsed %", r.lapsed_pct),
            ("benefits and harms", f"{lab} | current %", r.current_pct),
            ("benefits and harms", f"{lab} | q raw", r.raw_q),
            ("benefits and harms", f"{lab} | aOR", r.m1_estimate),
            ("benefits and harms", f"{lab} | CI lo", r.m1_ci_lo),
            ("benefits and harms", f"{lab} | CI hi", r.m1_ci_hi),
            ("benefits and harms", f"{lab} | q adj", r.m1_q),
        ]
    for col in [
        col for col in ITEM_LABELS if col.startswith("benefit_") or col == "any_benefit"
    ]:
        r, lab = items.loc[col], ITEM_LABELS[col]
        out += [
            ("benefit gap", f"{lab} | aOR M1", r.m1_estimate),
            ("benefit gap", f"{lab} | aOR M2 (+breadth)", r.m2_estimate),
            ("benefit gap", f"{lab} | M2 CI lo", r.m2_ci_lo),
            ("benefit gap", f"{lab} | M2 CI hi", r.m2_ci_hi),
            ("benefit gap", f"{lab} | q M2", r.m2_q),
            ("benefit gap", f"{lab} | % gap explained", r.pct_gap_explained),
        ]
    for col, lab in COUNT_LABELS.items():
        r = counts.loc[col]
        out += [
            ("benefits and harms counts", f"{lab} | lapsed mean", r.lapsed_mean),
            ("benefits and harms counts", f"{lab} | current mean", r.current_mean),
            ("benefits and harms counts", f"{lab} | p raw (MW)", r.raw_p),
            ("benefits and harms counts", f"{lab} | adj diff", r.m1_estimate),
            ("benefits and harms counts", f"{lab} | CI lo", r.m1_ci_lo),
            ("benefits and harms counts", f"{lab} | CI hi", r.m1_ci_hi),
            ("benefits and harms counts", f"{lab} | p adj", r.m1_p),
            ("benefits and harms counts", f"{lab} | q adj", r.m1_q),
        ]
        if col == "n_benefits":
            out += [
                ("benefit gap", "Number of benefits | diff M1", r.m1_estimate),
                (
                    "benefit gap",
                    "Number of benefits | diff M2 (+breadth)",
                    r.m2_estimate,
                ),
                ("benefit gap", "Number of benefits | M2 CI lo", r.m2_ci_lo),
                ("benefit gap", "Number of benefits | M2 CI hi", r.m2_ci_hi),
                ("benefit gap", "Number of benefits | M1 CI lo", r.m1_ci_lo),
                ("benefit gap", "Number of benefits | M1 CI hi", r.m1_ci_hi),
                ("benefit gap", "Number of benefits | p M2", r.m2_p),
                (
                    "benefit gap",
                    "Number of benefits | % gap explained",
                    r.pct_gap_explained,
                ),
            ]
    return out


def breadth_statistics(breadth):
    """The breadth, experience and light-current statistics.

    Args:
        breadth: run_breadth.run().

    Returns:
        A list of (analysis, stat, value) triples.
    """
    out = []
    measures = [(c, lab, "aOR") for c, lab in BREADTH_LABELS.items()] + [
        (c, lab, "diff") for c, lab in BREADTH_COUNT_LABELS.items()
    ]
    for col, lab, kind in measures:
        r = breadth["breadth"].loc[col]
        lapsed, current = (
            (r.lapsed_pct, r.current_pct)
            if kind == "aOR"
            else (r.lapsed_mean, r.current_mean)
        )
        out += [
            ("breadth", f"{lab} | lapsed", lapsed),
            ("breadth", f"{lab} | current", current),
            ("breadth", f"{lab} | q raw", r.raw_q),
            ("breadth", f"{lab} | {kind}", r.adj_estimate),
            ("breadth", f"{lab} | CI lo", r.adj_ci_lo),
            ("breadth", f"{lab} | CI hi", r.adj_ci_hi),
            ("breadth", f"{lab} | q adj", r.adj_q),
        ]
    for col, lab in [("tenure_1y", "Tenure 1+ yr"), ("n_tried", "Each chatbot tried")]:
        r = breadth["who_lapses"].loc[col]
        out += [
            ("breadth who-lapses", f"{lab} | aOR", r.estimate),
            ("breadth who-lapses", f"{lab} | CI lo", r.ci_lo),
            ("breadth who-lapses", f"{lab} | CI hi", r.ci_hi),
            ("breadth who-lapses", f"{lab} | q", r.q),
        ]
    out.append(
        (
            "breadth who-lapses",
            "pseudo-R2 (+experience)",
            breadth["fit_experience"].prsquared,
        )
    )
    for col, lab in LIGHT_LABELS.items():
        r = breadth["vs_light"].loc[col]
        out += [
            ("breadth vs light", f"{lab} | lapsed %", r.lapsed_pct),
            ("breadth vs light", f"{lab} | light %", r.light_pct),
            ("breadth vs light", f"{lab} | q raw", r.raw_q),
            ("breadth vs light", f"{lab} | aOR", r.adj_estimate),
            ("breadth vs light", f"{lab} | CI lo", r.adj_ci_lo),
            ("breadth vs light", f"{lab} | CI hi", r.adj_ci_hi),
            ("breadth vs light", f"{lab} | q adj", r.adj_q),
        ]
    return out


def sentiment_statistics(sentiment):
    """The sentiment statistics.

    Args:
        sentiment: run_sentiment.run().

    Returns:
        A list of (analysis, stat, value) triples.
    """
    out = []
    for col, lab in SENTIMENT_LABELS.items():
        r = sentiment["sentiment"].loc[col]
        out += [
            ("sentiment", f"{lab} | lapsed %", r.lapsed_pct),
            ("sentiment", f"{lab} | current %", r.current_pct),
            ("sentiment", f"{lab} | q raw", r.raw_q),
            ("sentiment", f"{lab} | aOR M1", r.m1_estimate),
            ("sentiment", f"{lab} | M1 CI lo", r.m1_ci_lo),
            ("sentiment", f"{lab} | M1 CI hi", r.m1_ci_hi),
            ("sentiment", f"{lab} | q M1", r.m1_q),
            ("sentiment", f"{lab} | aOR M2", r.m2_estimate),
            ("sentiment", f"{lab} | M2 CI lo", r.m2_ci_lo),
            ("sentiment", f"{lab} | M2 CI hi", r.m2_ci_hi),
            ("sentiment", f"{lab} | q M2", r.m2_q),
        ]
    return out


def set_aside_notes(benefits_harms, breadth, sentiment):
    """The control levels set aside for separation in each item's models.

    Args:
        benefits_harms: run_benefits_harms.run().
        breadth: run_breadth.run().
        sentiment: run_sentiment.run().

    Returns:
        A list of "analysis | column: note" lines, for the models with levels set aside.
    """
    models = []
    for col in ITEM_LABELS:
        if col in benefits_harms["dropped"]:
            models += [
                ("benefits and harms", col, benefits_harms["dropped"][col]["m1"]),
                ("benefit gap", col, benefits_harms["dropped"][col]["m2"]),
            ]
    models += [("breadth", col, breadth["dropped"][col]) for col in BREADTH_LABELS]
    models += [
        ("breadth vs light", col, breadth["light_dropped"][col]) for col in LIGHT_LABELS
    ]
    for col in SENTIMENT_LABELS:
        models += [
            ("sentiment", col, sentiment["dropped"][col]["m1"]),
            ("sentiment", col, sentiment["dropped"][col]["m2"]),
        ]
    return [
        f"{where} | {col}: {note}"
        for where, col, set_aside in models
        if (note := set_aside_note(set_aside))
    ]


def run_all(d, s):
    """Every statistic of the analysis scripts, plus the notes on control levels set aside.

    Args:
        d: The recoded descriptive sample, with `lapsed` (1/0), restricted to the two
            groups of interest.
        s: The recoded model sample, restricted the same way.

    Returns:
        (DataFrame with columns analysis, stat, value; list of notes on control levels set aside).
    """
    benefits_harms, breadth, sentiment = (
        run_benefits_harms.run(d, s),
        run_breadth.run(d, s),
        run_sentiment.run(d, s),
    )
    rows = (
        sample_statistics(d, s)
        + who_lapses_statistics(run_who_lapses.run(d, s))
        + benefits_harms_statistics(benefits_harms)
        + breadth_statistics(breadth)
        + sentiment_statistics(sentiment)
    )
    return (
        pd.DataFrame(rows, columns=["analysis", "stat", "value"]),
        set_aside_notes(benefits_harms, breadth, sentiment),
    )


# ---------------------------------------------------------------- comparison
def consistent_subset(df):
    """The current users and the consistent lapsed users (the inconsistent lapsed users dropped).

    A consistent lapsed user also gave the lowest answer to both present-tense usage
    questions: less than once a month, and less than 15 minutes a week.

    Args:
        df: A recoded sample.

    Returns:
        A copy of its current and consistent lapsed users.
    """
    consistent = (
        is_option(df, "USE_FREQUENCY", [6])  # less than once a month
        * is_option(df, "USE_TIME_WEEK", [1])  # less than 15 minutes
    )
    return df[(df["lapsed"] == 0) | ((df["lapsed"] == 1) & (consistent == 1))].copy()


def flag(row):
    """The comparison flags of one statistic.

    Args:
        row: A comparison row: stat, value_all and value_consistent.

    Returns:
        "NE", or the SIG, DIR and MAG flags that apply, joined by spaces ("" if none).
    """
    s, a, b = row.stat, row.value_all, row.value_consistent
    if np.isnan(a) != np.isnan(b):
        return "NE"
    if np.isnan(a):
        return ""
    flags = []
    if s.endswith(P_STATS):
        if (a < 0.05) != (b < 0.05):
            flags.append("SIG")
    elif "aOR" in s and "CI" not in s:
        if (a < 1) != (b < 1):
            flags.append("DIR")
        if abs(np.log(b / a)) > np.log(1.5):
            flags.append("MAG")
    elif s.endswith(("| diff", "| adj diff", "| diff M1", "| diff M2 (+breadth)")):
        if (a < 0) != (b < 0):
            flags.append("DIR")
        if abs(b - a) > 0.25 * abs(a):
            flags.append("MAG")
    # (not the current or light users' %)
    elif (
        s.endswith(("| lapsed %", "| lapsed", "| % gap explained")) and abs(b - a) > 10
    ):
        flags.append("MAG")
    return " ".join(flags)


def fmt(v, s):
    """A statistic's value as text for the report.

    Args:
        v: The value.
        s: The statistic's name.

    Returns:
        "n/e" for NaN; p- and q-values to 2-3 decimals ("<0.001"); shares to whole
        percent; counts to whole numbers; chi-squares to 1 decimal; anything else to 2.
    """
    if pd.isna(v):
        return "n/e"
    if s.endswith((*P_STATS, "| p (nominal)")):
        return "<0.001" if v < 0.001 else f"{v:.3f}" if v < 0.01 else f"{v:.2f}"
    if s.endswith(("%", "| lapsed", "| current", "| light %", "| % gap explained")):
        whole = abs(v) >= 10 or s.endswith("%") or "gap" in s
        return f"{v:.0f}" if whole else f"{v:.1f}"
    if "chi2" in s:
        return f"{v:.1f}"
    if s.startswith(("n ", "complete")):
        return f"{v:.0f}"
    return f"{v:.2f}"


def comparison_table(all_lapsed, consistent):
    """The two runs side by side, with the flags.

    Args:
        all_lapsed: run_all()'s statistics with all lapsed users.
        consistent: run_all()'s statistics with the consistent lapsed users.

    Returns:
        A DataFrame: analysis, stat, value_all, value_consistent and flag.
    """
    table = all_lapsed.merge(
        consistent, on=["analysis", "stat"], suffixes=("_all", "_consistent")
    )
    table["flag"] = table.apply(flag, axis=1)
    return table


def report_lines(table, notes_all, notes_consistent, sizes):
    """The comparison as Markdown.

    Args:
        table: comparison_table().
        notes_all: run_all()'s notes with all lapsed users.
        notes_consistent: run_all()'s notes with the consistent lapsed users.
        sizes: The group sizes: all, consistent (lapsed, descriptive sample), all_s,
            consistent_s (lapsed, model sample), current and current_s.

    Returns:
        The report's lines.
    """
    n_all, n_con = sizes["all"], sizes["consistent"]
    lines = [
        f"# Consistent lapsed (n = {n_con}) vs all lapsed (n = {n_all}): every statistic re-run",
        "",
        f'Consistent lapsed = lapsed users with USE_FREQUENCY = "Less than once a month" AND USE_TIME_WEEK = '
        f'"Less than 15 minutes" ({n_con} of {n_all}).',
        f"The consistent run compares these {n_con} to the same {sizes['current']} current users; the other "
        f"{n_all - n_con} lapsed users are excluded. Methods identical to the main run.",
        f"Shares, means and raw tests use the descriptive sample (n above); the models use the model sample "
        f"({sizes['consistent_s']} consistent of {sizes['all_s']} lapsed, vs {sizes['current_s']} current users, "
        f"before complete cases).",
        "",
        "Flags: SIG = significance (q < .05) differs; DIR = estimate on opposite side of null; MAG = aOR differs "
        "by > 1.5x, or difference by > 25%, or percentage by > 10 pts; NE = not estimable in one run only.",
        "",
    ]
    flagged = table[table.flag != ""]
    lines += ["## Flagged differences", ""]
    if len(flagged) == 0:
        lines.append("None.")
    else:
        lines += [
            f"| Analysis | Statistic | all lapsed (n = {n_all}) | consistent (n = {n_con}) | Flag |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r.analysis} | {r.stat} | {fmt(r.value_all, r.stat)} | {fmt(r.value_consistent, r.stat)} | "
            f"{r.flag} |"
            for _, r in flagged.iterrows()
        ]
    lines += ["", "## Full side-by-side", ""]
    for analysis in table.analysis.unique():
        lines += [
            f"### {analysis}",
            "",
            f"| Statistic | all lapsed (n = {n_all}) | consistent (n = {n_con}) | Flag |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {r.stat} | {fmt(r.value_all, r.stat)} | {fmt(r.value_consistent, r.stat)} | {r.flag} |"
            for _, r in table[table.analysis == analysis].iterrows()
        ]
        lines.append("")
    lines += [
        "## Control levels set aside",
        "",
        "A control level in which an item is never (or always) reported has no finite coefficient; those respondents",
        "are set aside for that model (utils/stats.py fit_logit). The lapsed estimate is unchanged by this.",
        "",
    ]
    for title, notes in [
        (f"All lapsed (n = {n_all})", notes_all),
        (f"Consistent (n = {n_con})", notes_consistent),
    ]:
        lines += [f"### {title}", ""] + ([f"- {n}" for n in notes] or ["None."]) + [""]
    return lines


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/lapsed_users/numbers_consistent_lapsed.csv;
# aibenefits/report/latex_macros/lapsed_users.py formats them as LaTeX macros. Nothing else in this
# file reads them.
def quoted_numbers(table, sizes):
    """The numbers the text quotes that are not a cell of a results CSV.

    Args:
        table: comparison_table().
        sizes: main()'s group sizes (all_s and consistent_s: lapsed users in the model sample).

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []

    # --- Consistent lapsed users in the lapsed regression sample
    rows.append(
        (
            "consistent_regression_n",
            sizes["consistent_s"],
            "consistent lapsed users, lapsed regression sample",
        )
    )
    rows.append(
        (
            "inconsistent_regression_n",
            sizes["all_s"] - sizes["consistent_s"],
            "lapsed users whose present-tense usage answers contradict lapsed use, lapsed regression sample",
        )
    )

    # --- The main comparisons: do they keep their direction, and grow, with consistent lapsed users?
    values = table.set_index(["analysis", "stat"]).loc[
        MAIN_COMPARISONS, ["value_all", "value_consistent"]
    ]
    is_ratio = np.array(
        [stat.split(" | ")[1].startswith("aOR") for _, stat in MAIN_COMPARISONS]
    )
    effect = values.apply(
        lambda v: np.where(is_ratio, np.log(v), v)
    )  # distance from the null, signed
    rows.append(
        (
            "main_comparisons_n",
            len(MAIN_COMPARISONS),
            "main comparisons of lapsed and current users",
        )
    )
    rows.append(
        (
            "same_direction_n",
            int(
                (
                    np.sign(effect["value_all"]) == np.sign(effect["value_consistent"])
                ).sum()
            ),
            "of which the estimate keeps its direction with consistent lapsed users",
        )
    )
    rows.append(
        (
            "larger_n",
            int((effect["value_consistent"].abs() > effect["value_all"].abs()).sum()),
            "of which the estimate is farther from the null with consistent lapsed users",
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
        description="Robustness: every lapsed-users statistic re-run with the consistent "
        "lapsed subgroup."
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
    """Re-run every analysis with the consistent lapsed users and write the comparison.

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
    d_consistent, s_consistent = consistent_subset(d), consistent_subset(s)
    all_lapsed, notes_all = run_all(d, s)
    consistent, notes_consistent = run_all(d_consistent, s_consistent)
    table = comparison_table(all_lapsed, consistent)
    sizes = dict(
        all=int(d["lapsed"].sum()),
        consistent=int(d_consistent["lapsed"].sum()),
        all_s=int(s["lapsed"].sum()),
        consistent_s=int(s_consistent["lapsed"].sum()),
        current=int((d["lapsed"] == 0).sum()),
        current_s=int((s["lapsed"] == 0).sum()),
    )

    results.mkdir(parents=True, exist_ok=True)
    table.to_csv(results / "consistent_vs_all.csv", index=False)
    (results / "consistent_vs_all.md").write_text(
        "\n".join(report_lines(table, notes_all, notes_consistent, sizes)) + "\n",
        encoding="utf-8",
    )
    numbers = quoted_numbers(table, sizes)
    numbers.to_csv(results / "numbers_consistent_lapsed.csv", index=False)

    flagged = table[table.flag != ""]
    print(f"{len(table)} statistics compared; {len(flagged)} flagged.")
    print(
        flagged[
            ["analysis", "stat", "value_all", "value_consistent", "flag"]
        ].to_string(index=False)
    )
    for title, notes in [("all lapsed", notes_all), ("consistent", notes_consistent)]:
        for n in notes:
            print(f"set aside [{title}] {n}")
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
