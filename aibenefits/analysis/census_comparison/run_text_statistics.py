"""Every number quoted in the descriptives text, computed from the core sample.

Prints the numbers, so the prose can be checked against the data in one run, and writes
the same lines to results/census_comparison/text_statistics.txt under --out-dir, and the
same values, unrounded, to results/census_comparison/numbers_text_statistics.csv (the
quoted_numbers section), which aibenefits/report/latex_macros/census_comparison.py formats as
LaTeX macros.

--sample defaults to core_sample.csv in data/processed/<version>/. Each statistic is an
unweighted share of all N respondents unless stated. The survey file holds the answers as
text, as in aibenefits.sample.codebook.CODEBOOK.

Run it from the repo root with:

    uv run python -m aibenefits.analysis.census_comparison.run_text_statistics [--sample PATH] [--out-dir DIR]
"""

import argparse
from pathlib import Path

import pandas as pd

from aibenefits.analysis.census_comparison.data import recode
from aibenefits.analysis.utils.recode import add_columns, is_option
from aibenefits.analysis.utils.results import numbers_table
from aibenefits.config import OUTPUTS, PROCESSED


# ---------------------------------------------------------------- indicators
def add_indicators(df):
    """Add the 0/1 indicators the descriptives text quotes.

    Args:
        df: The recoded core sample.

    Returns:
        A copy of df with ba_plus, income_below_100k, tenure_1y, daily and personal_use
        (1.0/0.0; a blank answer is 0, so each share is of all N).
    """
    return add_columns(
        df,
        {
            "ba_plus": df["education"].isin(["Bachelor's", "Graduate"]).astype(float),
            "income_below_100k": df["income"].isin(["<50k", "50-99k"]).astype(float),
            "tenure_1y": is_option(
                df, "USE_DURATION", [4, 5]
            ),  # 1-2 years, more than 2 years
            "daily": df["frequency"]
            .isin(["Multiple times a day", "About once a day"])
            .astype(float),
            "personal_use": is_option(
                df, "PERSONAL_USE_MOST_USED", [1, 2]
            ),  # yes, frequently/occasionally
        },
    )


# ---------------------------------------------------------------- statistics
def pct(mask, denominator):
    """A share in percent.

    Args:
        mask: A boolean (or 0/1) Series of the respondents with the trait.
        denominator: The respondents in the base.

    Returns:
        100 * (respondents with the trait) / denominator.
    """
    return 100 * mask.sum() / denominator


def text_statistics(sv):
    """The numbers quoted in the descriptives text.

    Args:
        sv: The recoded core sample.

    Returns:
        A list of (name, label, value, unit): name the statistic's snake_case name, unit "%"
        for a share, "" for a count.
    """
    n = len(sv)
    adults25 = sv["adult_25_plus"] == 1
    return [
        ("core_n", "Core sample size N", n, ""),
        (
            "ba_plus_25_plus_pct",
            f"Bachelor's degree or higher, among respondents 25+ (n = {adults25.sum()})",
            pct((sv["ba_plus"] == 1) & adults25, adults25.sum()),
            "%",
        ),
        (
            "ba_plus_pct",
            "Bachelor's degree or higher, all respondents",
            pct(sv["ba_plus"], n),
            "%",
        ),
        (
            "income_below_100k_pct",
            "Household income below $100,000 (share of all N; 'prefer not to respond' and "
            "blanks count in the denominator)",
            pct(sv["income_below_100k"], n),
            "%",
        ),
        (
            "tenure_over_year_pct",
            "Used chatbots for at least a year (1–2 years + more than 2 years)",
            pct(sv["tenure_1y"], n),
            "%",
        ),
        (
            "daily_pct",
            "Use chatbots at least daily (about once a day + multiple times a day)",
            pct(sv["daily"], n),
            "%",
        ),
        (
            "most_used_chatgpt_pct",
            "Most-used chatbot: ChatGPT",
            pct(sv["chatbot"] == "ChatGPT", n),
            "%",
        ),
        (
            "most_used_gemini_pct",
            "Most-used chatbot: Gemini",
            pct(sv["chatbot"] == "Gemini", n),
            "%",
        ),
        (
            "most_used_claude_pct",
            "Most-used chatbot: Claude",
            pct(sv["chatbot"] == "Claude", n),
            "%",
        ),
        (
            "second_chatbot_pct",
            "Regularly use another chatbot besides the most-used one (Yes)",
            pct(sv["second_chatbot"], n),
            "%",
        ),
        (
            "pays_personally_pct",
            "Personally pay for most-used chatbot (price > $0 per month)",
            pct(sv["pays_personally"], n),
            "%",
        ),
        (
            "outside_work_pct",
            "Use most-used chatbot outside work (frequently + occasionally)",
            pct(sv["personal_use"], n),
            "%",
        ),
        (
            "work_use_pct",
            "Use most-used chatbot for work (frequently + occasionally)",
            pct(sv["work_use"], n),
            "%",
        ),
    ]


def text_lines(statistics):
    """The statistics as aligned text lines.

    Args:
        statistics: text_statistics().

    Returns:
        One line per statistic: the label, padded, then the value (a share to one decimal).
    """
    width = max(len(label) for _, label, _, _ in statistics)
    return [
        f"{label:<{width}}  {value:>7.1f}{unit}"
        if unit
        else f"{label:<{width}}  {value:>7d}"
        for _, label, value, unit in statistics
    ]


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/census_comparison/numbers_text_statistics.csv;
# aibenefits/report/latex_macros/census_comparison.py formats them as LaTeX macros. Nothing else in
# this file reads them.
def quoted_numbers(statistics):
    """The numbers the text quotes that are not a cell of a results CSV.

    The text statistics, which text_statistics.txt holds only as rounded text, on the core
    sample (shares of all N unless stated).

    Args:
        statistics: text_statistics().

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    # --- The descriptives text: sample, education, usage and chatbots
    for name, label, value, unit in statistics:
        rows.append((name, value, f"{label} ({unit})" if unit else label))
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
        description="Every number quoted in the descriptives text, from the core sample."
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
        help="outputs folder; results/census_comparison/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Compute the text's numbers, print them and write them to text_statistics.txt and numbers_text_statistics.csv.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "census_comparison"
    df = add_indicators(
        recode(pd.read_csv(args.sample, low_memory=False, float_precision="round_trip"))
    )
    statistics = text_statistics(df)
    lines = text_lines(statistics)
    results.mkdir(parents=True, exist_ok=True)
    (results / "text_statistics.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    numbers = quoted_numbers(statistics)
    numbers.to_csv(results / "numbers_text_statistics.csv", index=False)

    print(f"Sample: {args.sample}")
    print(f"Respondents: {len(df):,}")
    print(f"Results: {results}")
    print("\n=== Text statistics ===")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
