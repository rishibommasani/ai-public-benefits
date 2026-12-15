"""What is associated with current impact ratings?

Nested OLS of the current 1-5 rating (HC3), on one common sample: the complete cases of
M4 (utils/stats.py), with the CBI standardized on those rows:
  M1  demographics
  M2  + usage (frequency, weekly time, breadth)
  M3  + most-used chatbot (ChatGPT / Claude / Gemini)
  M4  + standardized CBI

R^2 contributions of those three blocks are Shapley-Owen shares of M4's R^2 (averaged over
every order of entry). Nested M1-M4 and their fixed-order delta R^2 remain as fit
diagnostics.

Outcome: current rating only (the overall-opinion analysis showed current and future track
closely).

BH: one joint Wald test per predictor in M4, with one family per block (demographics, usage,
chatbot, CBI), and the block each model adds as one more family; the coefficients carry
nominal p.

Reads --sample (default regression_sample.csv). Writes CSVs to
<out-dir>/results/public_opinion/, and numbers_opinion_predictors.csv: the numbers the text
quotes that no results CSV holds (the quoted_numbers section), which
aibenefits/report/latex_macros/public_opinion.py formats as LaTeX macros.

Run it from the repo root with:

    uv run python -m aibenefits.analysis.public_opinion.run_opinion_predictors [--sample PATH] [--out-dir DIR]
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from aibenefits.analysis.public_opinion.data import FREQ_SCORE, recode
from aibenefits.analysis.utils.recode import (
    DEMOGRAPHIC_LABELS,
    DEMOGRAPHIC_VARIABLES,
    DEMOGRAPHICS,
    MAIN_CHATBOTS,
    add_columns,
    option_number,
)
from aibenefits.analysis.utils.results import fit_summary, model_tables, numbers_table
from aibenefits.analysis.utils.stats import (
    add_q,
    blocks_of,
    fit_nested,
    joint_tests,
    r_squared,
    shapley_owen,
    standardize,
)
from aibenefits.config import OUTPUTS, PROCESSED

# The model sample has only the three main chatbots: their dummies (vs ChatGPT)
THREE_CHATBOT_EFFECTS = ["chatbot=Claude", "chatbot=Gemini"]

# The usage regressors: frequency and weekly time as linear scores (add_scores), and breadth
USAGE_SCORES = ["freq_score", "time_score", "n_domains"]
# The nested specifications: {model: regressor columns}
SPECIFICATIONS = {
    "M1": DEMOGRAPHICS,
    "M2": DEMOGRAPHICS + USAGE_SCORES,
    "M3": DEMOGRAPHICS + USAGE_SCORES + THREE_CHATBOT_EFFECTS,
    "M4": DEMOGRAPHICS + USAGE_SCORES + THREE_CHATBOT_EFFECTS + ["cbi_z"],
}
MODEL_LABELS = {
    "M1": "Demographics",
    "M2": "+ Usage (frequency, time, breadth)",
    "M3": "+ Most-used chatbot",
    "M4": "+ CBI (standardized)",
}
# Shapley-Owen blocks of M4 (same groups the nested models add)
SHAPLEY_BLOCKS = {
    "Demographics": DEMOGRAPHICS,
    "Usage": USAGE_SCORES,
    "Chatbot": THREE_CHATBOT_EFFECTS,
    "Benefits index": ["cbi_z"],
}
# Predictors, each tested jointly over its terms: {variable: label}
PREDICTORS = {
    **DEMOGRAPHIC_LABELS,
    "freq_score": "Frequency",
    "time_score": "Weekly time",
    "n_domains": "Breadth",
    "chatbot": "Chatbot (vs ChatGPT)",
    "cbi_z": "CBI",
}
# The block each model adds to the one before it: (model, label, variables)
BLOCKS = [
    ("M1", "Demographics", DEMOGRAPHIC_VARIABLES),
    ("M2", "Usage", USAGE_SCORES),
    ("M3", "Chatbot (vs ChatGPT)", ["chatbot"]),
    ("M4", "CBI", ["cbi_z"]),
]
# Labeled M4 terms (the coefficient figure's rows, in order): the usage, chatbot and CBI
# blocks. Demographics are estimated in the model but shown in the table, not the figure.
PLOT_TERMS = [
    ("freq_score", "Frequency: one category"),
    ("time_score", "Weekly time: one category"),
    ("n_domains", "Breadth: one activity"),
    *((f"chatbot={name}", f"{name} vs ChatGPT") for name in ["Claude", "Gemini"]),
    ("cbi_z", "CBI: one SD"),
]


# ---------------------------------------------------------------- scores
def add_scores(df):
    """Add usage frequency and weekly time as linear scores.

    Args:
        df: The recoded sample.

    Returns:
        A copy of df with freq_score (FREQ_SCORE, 1 = about once a week or less ... 4 =
        multiple times a day) and time_score (the USE_TIME_WEEK option, 1 = less than 15
        minutes ... 8 = more than 20 hours); NaN if blank.
    """
    return add_columns(
        df,
        {
            "freq_score": df["frequency"].map(FREQ_SCORE),
            "time_score": option_number(df, "USE_TIME_WEEK"),
        },
    )


# ---------------------------------------------------------------- sample
def three_chatbot_sample(reg):
    """The model sample: the three main chatbots' users, complete on M4's variables.

    Args:
        reg: The recoded regression sample.

    Returns:
        Its rows with ChatGPT, Claude or Gemini as the most-used chatbot and every M4
        variable present, with cbi_z, the CBI standardized on those rows.
    """
    three = reg[reg["chatbot"].isin(MAIN_CHATBOTS)]
    three = three.dropna(
        subset=["current", "cbi", *DEMOGRAPHICS, *USAGE_SCORES, *THREE_CHATBOT_EFFECTS]
    ).copy()
    three["cbi_z"] = standardize(three["cbi"])
    return three


def sample_notes(reg, three):
    """The sample's sizes and the means quoted with the models.

    Args:
        reg: The recoded regression sample.
        three: The model sample (three_chatbot_sample).

    Returns:
        A one-row DataFrame of counts and means.
    """
    return pd.DataFrame(
        [
            {
                "n_regression": len(reg),
                "n_three_chatbots": int(reg["chatbot"].isin(MAIN_CHATBOTS).sum()),
                "n_complete_cases": len(three),
                "n_excluded_other": int((~reg["chatbot"].isin(MAIN_CHATBOTS)).sum()),
                "mean_current": three["current"].mean(),
                "mean_cbi": three["cbi"].mean(),
                "sd_cbi": three["cbi"].std(ddof=1),
                "n_chatgpt": int((three["chatbot"] == "ChatGPT").sum()),
                "n_claude": int((three["chatbot"] == "Claude").sum()),
                "n_gemini": int((three["chatbot"] == "Gemini").sum()),
                "n_income_prefer_not": int(
                    (three["income"] == "Prefer not to respond").sum()
                ),
            }
        ]
    )


# ---------------------------------------------------------------- nested models
def nested_fit(fits):
    """Each nested model's size and R^2, with its gain over the model before.

    Fixed-order delta_r2 is a fit diagnostic; reported R^2 contributions use
    shapley_decomposition() instead.

    Args:
        fits: {model: (fit, set_aside)} from stats.fit_nested.

    Returns:
        One row per model: model, block, n, k, r2, adj_r2 and delta_r2.
    """
    rows, previous = [], 0.0
    for name, (fit, _) in fits.items():
        row = {"model": name, "block": MODEL_LABELS[name], **fit_summary(fit)}
        row["delta_r2"] = row["r2"] - previous
        previous = row["r2"]
        rows.append(row)
    return pd.DataFrame(rows)


def shapley_decomposition(three):
    """Shapley-Owen R^2 shares of the M4 blocks.

    Args:
        three: The model sample (three_chatbot_sample), with cbi_z.

    Returns:
        A DataFrame: block, shapley (the block's contribution to R^2), share_of_r2 (that
        contribution over the full R^2), r2_full and n.
    """
    r2 = partial(r_squared, three["current"], three)
    full = r2([column for block in SHAPLEY_BLOCKS.values() for column in block])
    shares = shapley_owen(SHAPLEY_BLOCKS, r2)
    assert np.isclose(sum(shares.values()), full), "Shapley shares do not add up to R^2"
    return pd.DataFrame(
        [
            {
                "block": block,
                "shapley": shares[block],
                "share_of_r2": shares[block] / full,
                "r2_full": full,
                "n": len(three),
            }
            for block in SHAPLEY_BLOCKS
        ]
    )


def joint_test_table(fits):
    """Joint Wald tests, with BH q-values within each family.

    The predictors: one test per predictor (a categorical one over its levels) in M4, the
    fullest model; one family per block the nested models add (demographics, usage,
    chatbot, CBI). The predictors are not tested in M1-M3, whose coefficients carry nominal
    p. The blocks: the block each nested model adds, tested in the model where it first
    appears; one more family.

    Args:
        fits: {model: (fit, set_aside)} from stats.fit_nested.

    Returns:
        One row per test: family, model, test, statistic, df, p, n and q.
    """
    block_of = {
        variable: label for _, label, variables in BLOCKS for variable in variables
    }
    m4 = fits["M4"][0]
    terms = blocks_of(m4.params.index)
    predictors = joint_tests(
        m4, {label: terms[variable] for variable, label in PREDICTORS.items()}
    )
    predictors.insert(0, "family", [block_of[variable] for variable in PREDICTORS])
    predictors.insert(1, "model", "M4")
    tables = [predictors]
    for model, label, variables in BLOCKS:
        fit = fits[model][0]
        terms = blocks_of(fit.params.index)
        block = joint_tests(
            fit, {label: [t for v in variables for t in terms.get(v, [])]}
        )
        block.insert(0, "family", "blocks")
        block.insert(1, "model", model)
        tables.append(block)
    table = pd.concat(tables, ignore_index=True).rename(columns={"variable": "test"})
    return add_q(table, by="family")


def m4_coefficients(coefs):
    """The M4 coefficients, labeled for the figure where a label exists.

    Args:
        coefs: The coefficients table.

    Returns:
        Its M4 rows with a label column (the term where there is no label).
    """
    m4 = coefs[coefs["model"] == "M4"].copy()
    labels = dict(PLOT_TERMS)
    m4["label"] = m4["term"].map(lambda t: labels.get(t, t))
    return m4


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/public_opinion/numbers_opinion_predictors.csv;
# aibenefits/report/latex_macros/public_opinion.py formats them as LaTeX macros. Nothing else in
# this file reads them.
def quoted_numbers(coefs):
    """The numbers the text quotes that are not a cell of a results CSV.

    Args:
        coefs: The coefficients table (model_tables()).

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    # --- Predictors of views: women vs men in M4 (the model's term is men vs women)
    men = coefs[(coefs["model"] == "M4") & (coefs["term"] == "gender=Male")].iloc[0]
    rows.append(
        (
            "women_vs_men_coef",
            -men["estimate"],
            "women vs men, M4 (points on the 1-5 rating)",
        )
    )
    rows.append(("women_vs_men_ci_lo", -men["ci_hi"], "its 95% CI, lower bound"))
    rows.append(("women_vs_men_ci_hi", -men["ci_lo"], "its 95% CI, upper bound"))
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
        description="Predictors: nested OLS of the current impact rating on demographics, "
        "usage, chatbot and CBI."
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=PROCESSED / "regression_sample.csv",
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
    """Fit the nested models and write their tables.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "public_opinion"
    reg = add_scores(
        recode(pd.read_csv(args.sample, low_memory=False, float_precision="round_trip"))
    )
    three = three_chatbot_sample(reg)

    fits = fit_nested("ols", three["current"], three, SPECIFICATIONS)
    coefs, _ = model_tables(
        {name: fit for name, (fit, _) in fits.items()}
    )  # OLS: nothing set aside
    tables = {
        "predictors_sample": sample_notes(reg, three),
        "predictors_nested_fit": nested_fit(fits),
        "predictors_shapley": shapley_decomposition(three),
        "predictors_joint": joint_test_table(fits),
        "predictors_coefficients": coefs,
        "predictors_coefficients_m4": m4_coefficients(coefs),
    }
    results.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(results / f"{name}.csv", index=False)
    numbers = quoted_numbers(coefs)
    numbers.to_csv(results / "numbers_opinion_predictors.csv", index=False)

    print(f"Sample: {args.sample}")
    print(
        f"Respondents: {len(reg):,}; the three chatbots' users, complete cases: {len(three):,}"
    )
    print(f"Results: {results}")
    print("\n=== Nested fit (diagnostic delta R^2) ===")
    print(tables["predictors_nested_fit"].round(4).to_string(index=False))
    print("\n=== Shapley-Owen R^2 shares (M4) ===")
    shapley = tables["predictors_shapley"].copy()
    shapley["shapley_pp"] = 100 * shapley["shapley"]
    shapley["share_pct"] = 100 * shapley["share_of_r2"]
    print(
        shapley[["block", "shapley_pp", "share_pct", "r2_full", "n"]]
        .round(4)
        .to_string(index=False)
    )
    print("\n=== Joint tests ===")
    print(tables["predictors_joint"].round(4).to_string(index=False))
    print("\n=== M4 coefficients (selected) ===")
    m4 = tables["predictors_coefficients_m4"]
    show = m4[m4["term"].isin([t for t, _ in PLOT_TERMS])]
    print(
        show[["label", "estimate", "ci_lo", "ci_hi", "p"]]
        .round(3)
        .to_string(index=False)
    )
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
