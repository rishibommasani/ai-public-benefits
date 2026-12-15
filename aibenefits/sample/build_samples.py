"""Build every analytic sample used in the paper, from the public survey file.

Input (--input, default config.PUBLIC, in data/public/nov_2026/; committed):

    survey_responses_public.csv   Qualtrics responses, answers as text, with the question
                                  text as a second header row. It holds the main-survey
                                  responses with a completion code, already without those
                                  not approved on Prolific and the duplicate submission
                                  (2,165 -> 2,149), plus 17 never-users who finished the
                                  survey without a code: 2,166 rows. Open-text answers are
                                  included (redacted).

Each respondent gets a `respondent_id` (P0001, P0002, ...: the row of the public file).

Stage 1: the core-sample filters (reCAPTCHA, duration, attention checks, chatbot use),
keeping current AND lapsed chatbot users (1,853 current + 121 lapsed = 1,974).

Stage 2 (quality_checks.py): the team's quality checks and the covariate check, run on
every respondent and stored as flags. Each sample is a combination of flags:

    sample            who                 checks applied                    n (nov_2026)
    regression        current users       quality checks + covariate check  1,707
    lapsed            current + lapsed    quality checks except "uses no    1,916
                                          personal-use domain"; no covariate
                                          check (lapsed users often use none)

Outputs (in --out-dir, default data/processed/nov_2026/; none of them is committed):

    core_sample.csv               current users (1,853), + CBI columns
    core_sample_with_lapsed.csv   current + lapsed users, with `lapsed_user` (1,974),
                                  + CBI columns
    regression_sample.csv         + CBI columns (b1 b2 h domains_used cbi)
    lapsed_sample.csv             with `lapsed_user`
    sample_flow.csv               respondents dropped at each step of each sample
    numbers_build_samples.csv     numbers the text quotes that sample_flow.csv does not hold
                                  (the quoted_numbers section), formatted as LaTeX macros by
                                  aibenefits/report/latex_macros/samples.py

The CBI columns are b1 (number of the 8 positive effects ticked), b2 (average
usefulness, 0 to 4, across the domains used), h (number of the 11 harms ticked),
domains_used and cbi = 1/2 * (b1/8 + b2/4) - h/11. The index is missing for a respondent
whose effects answers are not valid (blank, or "None of these" ticked with another
effect) or who rates no domain.

Every sample also has the item-level validity columns (quality_checks.add_validity): the
descriptive statistics use them to drop an unusable answer rather than the respondent.

Every file has `respondent_id`, and every sample holds the answers as text, as in the
Qualtrics export (a select-all answer is its options' texts joined by commas).

Run:

    scripts/build_samples.sh [--input <public file>] [--out-dir <folder>]
    # or: uv run python -m aibenefits.sample.build_samples
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aibenefits.analysis.utils.results import numbers_table
from aibenefits.config import PROCESSED, PUBLIC
from aibenefits.sample.codebook import (
    CODEBOOK,
    DOMAINS,
    NEGATIVE_NONE_OF_THESE,
    POSITIVE_NONE_OF_THESE,
    USEFULNESS_0_4,
    domains_used,
    selected,
)
from aibenefits.sample.quality_checks import (
    COVARIATE_CHECK,
    EFFECTS_VALIDITY,
    QUALITY_CHECKS,
    add_validity,
    exclusive_option_valid,
    flag_checks,
)

# ---------------------------------------------------------------------------
# Stage 1: the core-sample filters
# ---------------------------------------------------------------------------

# Answers used by the filters.
ATTENTION_CHECK_1 = "Red,Green"  # instructed response
ATTENTION_CHECK_2 = "The right red circle is larger"  # visual
CURRENT_USER = CODEBOOK["EVER_USED_CHATBOT"][1]
LAPSED_USER = CODEBOOK["EVER_USED_CHATBOT"][2]  # used one, but not in the last 90 days

MIN_SECONDS = 240
MIN_RECAPTCHA = 0.5
KEEP_MISSING_RECAPTCHA = True


def read_responses(path):
    """Read the public survey file.

    Answers are stripped of surrounding spaces and tabs (not newlines).

    Args:
        path: The public survey file (choice text, not numeric values), whose second
            header row holds the question text.

    Returns:
        One row per response, every column a string (NaN if blank), plus `respondent_id`
        (P0001, P0002, ...: the row of the file) and the parsed columns the filters use:
        duration_sec, recaptcha.

    Raises:
        ValueError: The file holds numeric values rather than choice text.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, skiprows=[1])
    raw = raw.apply(lambda column: column.str.strip(" \t"))
    raw = raw.mask(raw.eq(""))
    if raw.ATTENTION_CHECK.fillna("").str.fullmatch(r"[\d,]+").any():
        raise ValueError(
            f"{path} has numeric values, not choice text: export the choice text"
        )
    raw.insert(0, "respondent_id", [f"P{i:04d}" for i in range(1, len(raw) + 1)])
    raw["duration_sec"] = pd.to_numeric(raw["Duration (in seconds)"], errors="coerce")
    raw["recaptcha"] = pd.to_numeric(raw["Q_RecaptchaScore"], errors="coerce")
    return raw


def build_core(path):
    """Apply the core-sample filters, keeping current and lapsed users.

    The public file already excludes respondents not approved on Prolific and the
    duplicate submission, so the filters start from its rows, in its order.

    Args:
        path: The public survey file.

    Returns:
        (core, flow). `core` is one row per respondent, answers as text, with a
        boolean `lapsed_user` column. `flow` has one row per filter: `step`,
        `dropped` and `remaining`.
    """
    d = read_responses(path)
    flow = [("Responses in the public file", np.nan, len(d))]

    def step(name, keep):
        """Apply one filter: record its counts in flow and keep its rows in d.

        Args:
            name: The filter's description, as it appears in the flow table.
            keep: A boolean Series on d's index, True for a respondent who passes (NaN
                counts as failing).
        """
        nonlocal d
        keep = keep.fillna(False).astype(bool)
        flow.append((name, int((~keep).sum()), int(keep.sum())))
        d = d[keep]

    step(
        f"Qualtrics reCAPTCHA score below {MIN_RECAPTCHA}",
        (d.recaptcha >= MIN_RECAPTCHA) | (KEEP_MISSING_RECAPTCHA & d.recaptcha.isna()),
    )
    step("Completed in under four minutes", d.duration_sec >= MIN_SECONDS)
    step(
        "Failed attention check 1 (instructed response)",
        d.ATTENTION_CHECK.eq(ATTENTION_CHECK_1),
    )
    step("Failed attention check 2 (visual)", d.ATTENTION_CHECK2.eq(ATTENTION_CHECK_2))
    step(
        "Neither a current nor a lapsed chatbot user",
        d.EVER_USED_CHATBOT.isin([CURRENT_USER, LAPSED_USER]),
    )

    d["lapsed_user"] = d.EVER_USED_CHATBOT.eq(LAPSED_USER)
    d = d.reset_index(drop=True)
    return d, pd.DataFrame(flow, columns=["step", "dropped", "remaining"])


# ---------------------------------------------------------------------------
# Stage 2: the samples
# ---------------------------------------------------------------------------

# Each sample: (respondents, the checks applied in order). Respondents are "current"
# or "all" (current + lapsed).
SAMPLES = {
    "regression": ("current", [*QUALITY_CHECKS, COVARIATE_CHECK]),
    "lapsed": (
        "all",
        [c for c in QUALITY_CHECKS if c[0] != "drop_no_personal_domain"],
    ),
}


FLOW_COLUMNS = [
    "sample",
    "step",
    "dropped",
    "dropped_current",
    "dropped_lapsed",
    "remaining",
    "remaining_current",
    "remaining_lapsed",
]


def select(core, flags, sample):
    """The rows of `core` in `sample`, and the sample's flow table.

    Args:
        core: Current (and possibly lapsed) respondents.
        flags: flag_checks(core).
        sample: A key of SAMPLES.

    Returns:
        (rows, flow). `flow` has one row per check applied, counted among respondents
        who passed the earlier checks.
    """
    who, checks = SAMPLES[sample]
    keep = pd.Series(True, index=core.index) if who == "all" else ~core["lapsed_user"]
    lapsed = core["lapsed_user"]
    rows = [
        {
            "sample": sample,
            "step": "start" if who == "all" else "start (current users only)",
            "dropped": 0,
            "remaining": int(keep.sum()),
            "remaining_current": int((keep & ~lapsed).sum()),
            "remaining_lapsed": int((keep & lapsed).sum()),
        }
    ]
    for flag, reason, _ in checks:
        dropped = keep & flags[flag]
        keep = keep & ~flags[flag]
        rows.append(
            {
                "sample": sample,
                "step": reason,
                "dropped": int(dropped.sum()),
                "dropped_current": int((dropped & ~lapsed).sum()),
                "dropped_lapsed": int((dropped & lapsed).sum()),
                "remaining": int(keep.sum()),
                "remaining_current": int((keep & ~lapsed).sum()),
                "remaining_lapsed": int((keep & lapsed).sum()),
            }
        )
    return core[keep].copy(), pd.DataFrame(rows, columns=FLOW_COLUMNS)


# ---------------------------------------------------------------------------
# The Consumer AI Benefits Index (CBI)
# ---------------------------------------------------------------------------

# The index's parts; add_index adds them and cbi
INDEX_PARTS = ["b1", "b2", "h", "domains_used"]


def index_parts(row):
    """b1, b2, h and domains_used for one respondent.

    b2 is NaN for a respondent who rates no personal-use domain (possible in the core
    and lapsed-user samples, which keep them).

    Args:
        row: One respondent, answers as text.

    Returns:
        (b1, b2, h, domains_used): the number of positive effects ticked, the average
        usefulness (0 to 4) across the domains rated, the number of harms ticked, and the
        number of domains used. "None of these" counts as no effect.
    """
    positive = selected(
        row["POSITIVE_EFFECTS_SELECT_ALL"], "POSITIVE_EFFECTS_SELECT_ALL"
    ) - {POSITIVE_NONE_OF_THESE}
    negative = selected(
        row["NEGATIVE_EFFECTS_SELECT_ALL"], "NEGATIVE_EFFECTS_SELECT_ALL"
    ) - {NEGATIVE_NONE_OF_THESE}
    ratings = [
        USEFULNESS_0_4[row[f"PERSONAL_{DOMAINS[n - 1]}_USEFULNESS"]]
        for n in domains_used(row)
        if pd.notna(row[f"PERSONAL_{DOMAINS[n - 1]}_USEFULNESS"])
    ]
    b2 = sum(ratings) / len(ratings) if ratings else np.nan
    return len(positive), b2, len(negative), len(domains_used(row))


def add_index(df):
    """Add the index and its parts (INDEX_PARTS) to a sample.

    b1, h and so cbi are NaN where either effects answer is not valid (quality_checks.py).

    Args:
        df: Respondents, answers as text.

    Returns:
        A copy of df with b1, b2, h, domains_used and cbi = 1/2 * (b1/8 + b2/4) - h/11.
    """
    parts = pd.DataFrame(
        [index_parts(row) for _, row in df.iterrows()],
        columns=INDEX_PARTS,
        index=df.index,
    )
    effects_valid = pd.Series(True, index=df.index)
    for column, none_of_these in EFFECTS_VALIDITY.values():
        effects_valid &= exclusive_option_valid(df, column, none_of_these)
    if (
        not effects_valid.all()
    ):  # leaves the counts integers where every answer is valid
        parts.loc[~effects_valid, ["b1", "h"]] = np.nan
    df = df.assign(**{c: parts[c] for c in parts.columns})
    df["cbi"] = 0.5 * (df["b1"] / 8 + df["b2"] / 4) - df["h"] / 11
    return df


# ---------------------------------------------------------------------------
# Numbers quoted in the text
# ---------------------------------------------------------------------------


# Values the manuscript quotes that no column of sample_flow.csv holds. Written to
# data/processed/nov_2026/numbers_build_samples.csv; aibenefits/report/latex_macros/samples.py
# formats them as LaTeX macros. Nothing else in this file reads them.
def quoted_numbers(flow):
    """The numbers the text quotes that are not a cell of sample_flow.csv.

    Args:
        flow: The flow table written to sample_flow.csv.

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    core = flow[flow["sample"] == "core"]
    responses = core["remaining"].iloc[0]
    current = flow.loc[flow["sample"] == "regression", "remaining"].iloc[0]

    # --- Filtration: the public file to the core sample
    rows.append(
        (
            "quality_removed_n",
            responses - core["remaining"].iloc[-1],
            "responses removed by the quality filters (reCAPTCHA, duration, attention checks, chatbot use)",
        )
    )
    rows.append(
        (
            "core_share_of_responses_pct",
            100 * current / responses,
            "core sample (current users) as a share of the responses in the public file (%)",
        )
    )
    return numbers_table(rows)


def parse_args(argv=None):
    """Parse the command line.

    Args:
        argv: The arguments (None for sys.argv).

    Returns:
        The namespace, with input (the public survey file) and out_dir.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PUBLIC,
        help="the public survey file (default: %(default)s)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROCESSED,
        help="where to write the samples (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(args):
    """Build the core and analytic samples and write them, with the flow table, to out_dir.

    Prints each stage's flow table and each sample's size.

    Args:
        args: The namespace of parse_args.
    """
    args.out_dir.mkdir(parents=True, exist_ok=True)

    core, stage1 = build_core(args.input)
    stage1.insert(0, "sample", "core")
    flows = [stage1]
    print(stage1.to_string(index=False))
    flags = flag_checks(core)
    core = add_validity(core)

    with_lapsed = add_index(core)
    current = with_lapsed[~with_lapsed["lapsed_user"]].drop(columns="lapsed_user")
    with_lapsed.to_csv(args.out_dir / "core_sample_with_lapsed.csv", index=False)
    current.to_csv(args.out_dir / "core_sample.csv", index=False)

    outputs = [
        ("regression", "regression_sample.csv", True),
        ("lapsed", "lapsed_sample.csv", False),
    ]

    for sample, file_name, with_index in outputs:
        rows, flow = select(core, flags, sample)
        flows.append(flow)
        if with_index:
            rows = add_index(rows.drop(columns="lapsed_user"))
        rows.to_csv(args.out_dir / file_name, index=False)
        print(f"\n{sample}: {len(rows):,} rows -> {args.out_dir / file_name}")
        print(flow.drop(columns="sample").fillna("").to_string(index=False))

    flow = pd.concat(flows, ignore_index=True)
    flow = flow[FLOW_COLUMNS]
    flow.astype({c: "Int64" for c in flow.columns[2:]}).to_csv(
        args.out_dir / "sample_flow.csv", index=False
    )
    numbers = quoted_numbers(flow)
    numbers.to_csv(args.out_dir / "numbers_build_samples.csv", index=False)
    print("\n" + numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main(parse_args())
