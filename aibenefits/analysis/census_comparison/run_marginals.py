"""Survey vs US Census demographic marginals (age, gender, race, education), in the survey's own categories.

Inputs: the core sample (core_sample.csv in data/processed/<version>/, 1,853 current users,
all rows used), built by aibenefits/sample/build_samples.py, and two ACS 2024 1-year tables
from data.census.gov (geography: United States) in data/external/:
  ACS2024_S0101_age_and_sex.csv                table S0101 "Age and Sex"
  ACS2024_S1501_educational_attainment.csv     table S1501 "Educational Attainment"
                                               (population 25+; also carries race for the
                                               population 25+)

Outputs (under --out-dir, default outputs/, in its results/census_comparison/):
  marginals.csv                  one row per category: survey %, US %, delta (pp), survey
                                 counts, the Census rows each category maps to, and the
                                 block's header label;
                                 aibenefits/report/latex_tables/census_comparison.py makes
                                 the table from it
  sensitivity_checks.csv         education on all respondents (incl. 18-24) vs ACS adults
                                 25+, and on all respondents vs ACS adults 18+ (4 coarse
                                 categories)

Percentages are unweighted shares of all N respondents (education: all respondents aged
25+, to match the ACS universe). Respondents who left an item blank or chose "Prefer not to
say" appear in a "No response" row ("Prefer not to say or blank" for gender; no Census
equivalent), so every block sums to 100% of its n. Delta = survey - US, percentage points.

Category mapping (survey category <-> Census rows; the *_TO_CENSUS dicts in external_data.py):
- Age: the ACS five-year age bins summed to the survey buckets; 85 or older <-> "85 years
  and over". US = adults 18+.
- Gender: Male/Female <-> ACS sex, adults 18+. "Non-binary/third gender/other" has no Census
  row.
- Race: the survey is check-all-that-apply. One box checked -> that option; "Multi-racial"
  checked or 2+ boxes -> "Multi-racial". White <-> White alone, ..., Other <-> Some other
  race alone, Multi-racial <-> Two or more races. US = adults 25+ (the closest adult
  benchmark in the files).
- Education: Less than HS <-> "<9th grade" + "9th-12th, no diploma"; Master's + Doctoral +
  Professional <-> "Graduate or professional degree"; rest 1:1. US = adults 25+ (the ACS
  only publishes detailed attainment for 25+), so the table uses respondents aged 25+; the
  sensitivity file has all respondents.

Run it from the repo root with:

    uv run python -m aibenefits.analysis.census_comparison.run_marginals [--sample PATH] [--out-dir DIR]
        [--census-dir DIR] [--age-sex FILE] [--education FILE]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aibenefits.analysis.census_comparison.data import recode
from aibenefits.analysis.census_comparison.external_data import (
    AGE_LABELS,
    AGE_TO_CENSUS,
    EDU_COARSE,
    EDU_LABELS,
    EDU_TO_CENSUS,
    GENDER_LABELS,
    GENDER_TO_CENSUS,
    RACE_LABELS,
    RACE_TO_CENSUS,
    census_age_sex,
    census_s1501,
)
from aibenefits.analysis.utils.recode import add_columns, race_number, strict_map
from aibenefits.config import EXTERNAL, OUTPUTS, PROCESSED
from aibenefits.sample.codebook import CODEBOOK

NO_RESPONSE = "No response"
PREFER_NOT = "Prefer not to say or blank"  # the gender nonresponse row: both
S0101, S1501 = "ACS 2024 1-yr S0101", "ACS 2024 1-yr S1501"


# ---------------------------------------------------------------- survey categories
def by_text(column, labels):
    """{answer text: label} from {option number: label}; options not listed map to NaN.

    Args:
        column: The CODEBOOK column.
        labels: {option number: label}.

    Returns:
        {option text: label or NaN} for every option of the column.
    """
    return {
        text: labels.get(number, float("nan"))
        for number, text in CODEBOOK[column].items()
    }


def add_categories(df):
    """Add each respondent's survey categories of the marginals (external_data.py *_LABELS).

    Args:
        df: The recoded core sample.

    Returns:
        A copy of df with age_cat, gender_cat, race_cat and edu_cat (NaN: blank or a
        nonresponse option).

    Raises:
        ValueError: If an AGE, GENDER or EDUCATION answer is not a codebook option.
    """
    return add_columns(
        df,
        {
            "age_cat": strict_map(df["AGE"], by_text("AGE", AGE_LABELS), "AGE"),
            "gender_cat": strict_map(
                df["GENDER"], by_text("GENDER", GENDER_LABELS), "GENDER"
            ),
            "race_cat": race_number(df).map(RACE_LABELS),
            "edu_cat": strict_map(
                df["EDUCATION"], by_text("EDUCATION", EDU_LABELS), "EDUCATION"
            ),
        },
    )


# ---------------------------------------------------------------- shares
def shares(series, order, n, nonresponse_label=NO_RESPONSE):
    """Each category's count and unweighted share of all n respondents.

    Args:
        series: The respondents' categories (NaN: blank or refused).
        order: The categories, in the table's order.
        n: The respondents in the base.
        nonresponse_label: The trailing row collecting the blanks and refusals.

    Returns:
        {category: (count, % of n)}, with the nonresponse row last if any.
    """
    counts = series.fillna(nonresponse_label).value_counts()
    assert counts.sum() == n
    out = {c: (int(counts.get(c, 0)), 100 * counts.get(c, 0) / n) for c in order}
    extra = int(counts.get(nonresponse_label, 0))
    if extra:
        out[nonresponse_label] = (extra, 100 * extra / n)
    return out


def block_rows(block, note, denominator, survey, us, to_census, source):
    """One table row per category of a block.

    Args:
        block: The block's name (Age, Gender, Race, Education).
        note: The block's header note (its n and US universe).
        denominator: The survey respondents in the block's base.
        survey: shares() of the block.
        us: {category: US %}.
        to_census: {category: Census rows}.
        source: The Census table and universe.

    Returns:
        A list of row dicts: block, block_label (the block's header row in the table),
        category, census_rows, survey_n, survey_denominator, survey_pct, us_pct, delta_pp
        and us_source.
    """
    label = f"{block} ({note})"
    rows = []
    for category, (count, pct) in survey.items():
        us_pct = us.get(category, np.nan)
        rows.append(
            {
                "block": block,
                "block_label": label,
                "category": category,
                "census_rows": " + ".join(to_census.get(category, [])) or "(none)",
                "survey_n": count,
                "survey_denominator": denominator,
                "survey_pct": pct,
                "us_pct": us_pct,
                "delta_pp": pct - us_pct if not np.isnan(us_pct) else np.nan,
                "us_source": source,
            }
        )
    return rows


# ---------------------------------------------------------------- tables
def marginals(sv, census):
    """The survey's marginals next to the Census benchmarks.

    Args:
        sv: The recoded core sample.
        census: The benchmarks: age, sex, education and race (% of the universe).

    Returns:
        One row per block and category (block_rows), in the order Age, Gender, Race,
        Education.
    """
    n = len(sv)
    is25 = sv["adult_25_plus"] == 1  # the ACS reports detailed education for 25+ only
    n25 = int(is25.sum())
    sample = f"n = {n:,}"
    rows = []
    rows += block_rows(
        "Age",
        f"{sample}; US: adults 18+, ACS 2024",
        n,
        shares(sv["age_cat"], list(AGE_TO_CENSUS), n),
        census["age"],
        AGE_TO_CENSUS,
        S0101 + " (18+)",
    )
    rows += block_rows(
        "Gender",
        f"{sample}; US: sex, adults 18+, ACS 2024",
        n,
        shares(
            sv["gender_cat"],
            list(GENDER_LABELS.values()),
            n,
            nonresponse_label=PREFER_NOT,
        ),
        census["sex"],
        GENDER_TO_CENSUS,
        S0101 + " (18+)",
    )
    rows += block_rows(
        "Race",
        f"{sample}; US: adults 25+, ACS 2024",
        n,
        shares(sv["race_cat"], list(RACE_LABELS.values()), n),
        census["race"],
        RACE_TO_CENSUS,
        S1501 + " (25+)",
    )
    rows += block_rows(
        "Education",
        f"respondents 25+, n = {n25:,}; US: adults 25+, ACS 2024",
        n25,
        shares(sv.loc[is25, "edu_cat"], list(EDU_TO_CENSUS), n25),
        census["education"],
        EDU_TO_CENSUS,
        S1501 + " (25+)",
    )
    return pd.DataFrame(rows)


def sensitivity_checks(sv, census):
    """Education on all respondents, vs the ACS 25+ and the ACS 18+ benchmarks.

    Args:
        sv: The recoded core sample.
        census: The benchmarks: education (25+) and education_18plus (coarse, 18+).

    Returns:
        One row per check and category: check, category, survey_pct, us_pct_main,
        us_pct_alt, delta_main (the main table's respondents 25+) and delta_alt.
    """
    n = len(sv)
    education = census["education"]
    main_table = shares(
        sv.loc[sv["adult_25_plus"] == 1, "edu_cat"],
        list(EDU_TO_CENSUS),
        int(sv["adult_25_plus"].sum()),
    )
    rows = []
    for category, (_, pct) in shares(sv["edu_cat"], list(EDU_TO_CENSUS), n).items():
        rows.append(
            {
                "check": f"education: all respondents incl. 18-24 (n={n}) vs ACS adults 25+ (main table uses "
                "respondents 25+)",
                "category": category,
                "survey_pct": pct,
                "us_pct_main": education.get(category, np.nan),
                "us_pct_alt": education.get(category, np.nan),
                "delta_main": main_table[category][1] - education[category]
                if category in education
                else np.nan,
                "delta_alt": pct - education[category]
                if category in education
                else np.nan,
            }
        )
    education_18 = census["education_18plus"]
    for category, (_, pct) in shares(
        sv["edu_cat"].map(EDU_COARSE), list(education_18), n
    ).items():
        rows.append(
            {
                "check": "education: all respondents vs ACS adults 18+, 4 coarse categories",
                "category": category,
                "survey_pct": pct,
                "us_pct_main": np.nan,
                "us_pct_alt": education_18.get(category, np.nan),
                "delta_main": np.nan,
                "delta_alt": pct - education_18[category]
                if category in education_18
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    """The command-line options.

    Args:
        argv: The arguments (default: sys.argv).

    Returns:
        The parsed options: sample, census_dir, age_sex, education and out_dir.
    """
    p = argparse.ArgumentParser(
        description="Survey vs US Census marginals: age, gender, race and education."
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=PROCESSED / "core_sample.csv",
        help="analytic sample to read (default: %(default)s)",
    )
    p.add_argument(
        "--census-dir",
        type=Path,
        default=EXTERNAL,
        help="folder of the ACS tables (default: %(default)s)",
    )
    p.add_argument(
        "--age-sex",
        default="ACS2024_S0101_age_and_sex.csv",
        help="the S0101 table's file name",
    )
    p.add_argument(
        "--education",
        default="ACS2024_S1501_educational_attainment.csv",
        help="the S1501 table's file name",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS,
        help="outputs folder; results/census_comparison/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Compare the survey's marginals with the Census and write the tables.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "census_comparison"
    age, sex, adults18 = census_age_sex(args.census_dir / args.age_sex)
    education, race, education_18plus, pop25 = census_s1501(
        args.census_dir / args.education
    )
    census = dict(
        age=age,
        sex=sex,
        education=education,
        race=race,
        education_18plus=education_18plus,
    )
    sv = add_categories(
        recode(pd.read_csv(args.sample, low_memory=False, float_precision="round_trip"))
    )

    # full precision: aibenefits/report/latex_tables/census_comparison.py rounds these for the table
    tables = {
        "marginals": marginals(sv, census),
        "sensitivity_checks": sensitivity_checks(sv, census),
    }
    results.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(results / f"{name}.csv", index=False)

    print(f"Sample: {args.sample}")
    print(
        f"Respondents: {len(sv):,} (all rows); aged 25+ (education block): {int(sv['adult_25_plus'].sum()):,}"
    )
    print(
        f"Census denominators (ACS 2024 1-yr): adults 18+ = {adults18:,.0f}; adults 25+ = {pop25:,.0f}"
    )
    print(f"Results: {results}")
    print("\n=== Sensitivity checks ===")
    print(
        tables["sensitivity_checks"].to_string(
            index=False, float_format=lambda x: f"{x:.1f}"
        )
    )


if __name__ == "__main__":
    main()
