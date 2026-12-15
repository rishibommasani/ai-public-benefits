"""The census_comparison Census benchmarks: ACS 2024 1-year, from data.census.gov
(geography: United States), in data/external/.

census_age_sex (S0101) and census_s1501 (S1501) read them, as % within each stated
universe; the *_LABELS are the survey's own categories, and *_TO_CENSUS map each of them
to its Census rows.
"""

import numpy as np
import pandas as pd

from aibenefits.sample.codebook import CODEBOOK

# ----------------------------------------------------------------- survey categories
# Survey categories as labeled in the marginals table: {option number: label}
AGE_LABELS = {
    1: "18–24",
    2: "25–34",
    3: "35–44",
    4: "45–54",
    5: "55–64",
    6: "65–74",
    7: "75–84",
    8: "85 or older",
}
# "Prefer not to say" (4) is a nonresponse
GENDER_LABELS = {n: CODEBOOK["GENDER"][n] for n in [1, 2, 3]}
# RACE is select-all: several races ticked count as Multi-racial (utils.recode.race_number)
RACE_LABELS = {n: CODEBOOK["RACE"][n] for n in [1, 2, 3, 4, 5, 7, 6]}
# The three graduate options are combined; the ACS reports them as one
GRADUATE = "Master's, professional (JD, MD), or doctoral degree"
EDU_LABELS = {
    1: CODEBOOK["EDUCATION"][1],
    2: "High school graduate (or equivalent, incl. GED)",
    3: CODEBOOK["EDUCATION"][3],
    4: CODEBOOK["EDUCATION"][4],
    5: CODEBOOK["EDUCATION"][5],
    6: GRADUATE,
    7: GRADUATE,
    8: GRADUATE,
}


# ----------------------------------------------------------------- Census rows
# Each survey category (table label) and the Census rows it maps to
AGE_TO_CENSUS = {
    AGE_LABELS[n]: rows
    for n, rows in {
        1: ["SELECTED AGE CATEGORIES > 18 to 24 years"],
        2: ["AGE > 25 to 29 years", "AGE > 30 to 34 years"],
        3: ["AGE > 35 to 39 years", "AGE > 40 to 44 years"],
        4: ["AGE > 45 to 49 years", "AGE > 50 to 54 years"],
        5: ["AGE > 55 to 59 years", "AGE > 60 to 64 years"],
        6: ["AGE > 65 to 69 years", "AGE > 70 to 74 years"],
        7: ["AGE > 75 to 79 years", "AGE > 80 to 84 years"],
        8: ["AGE > 85 years and over"],
    }.items()
}

GENDER_TO_CENSUS = {
    GENDER_LABELS[n]: rows
    for n, rows in {
        1: ["18 years and over (Male)"],
        2: ["18 years and over (Female)"],
        3: [],
    }.items()
}

RACE_TO_CENSUS = {
    RACE_LABELS[n]: rows
    for n, rows in {  # labels as in S1501 (adults 25+)
        1: ["White alone"],
        2: ["Black alone"],
        3: ["American Indian or Alaska Native alone"],
        4: ["Asian alone"],
        5: ["Native Hawaiian and Other Pacific Islander alone"],
        7: ["Some other race alone"],
        6: ["Two or more races"],
    }.items()
}
EDU_TO_CENSUS = {
    EDU_LABELS[n]: rows
    for n, rows in {
        1: ["Less than 9th grade", "9th to 12th grade, no diploma"],
        2: ["High school graduate (includes equivalency)"],
        3: ["Some college, no degree"],
        4: ["Associate's degree"],
        5: ["Bachelor's degree"],
        6: ["Graduate or professional degree"],
    }.items()
}
EDU_COARSE = {
    EDU_LABELS[n]: category
    for n, category in {  # the 4 ACS categories for ages 18-24 (sensitivity check)
        1: "Less than high school graduate",
        2: "High school graduate (includes equivalency)",
        3: "Some college or associate's degree",
        4: "Some college or associate's degree",
        5: "Bachelor's degree or higher",
        6: "Bachelor's degree or higher",
    }.items()
}


# ----------------------------------------------------------------- reading
# The tables' estimate columns and row-label paths (load_census_table)
TOTAL, MALE, FEMALE = (
    "United States!!Total!!Estimate",
    "United States!!Male!!Estimate",
    "United States!!Female!!Estimate",
)
TOTAL_POPULATION = "Total population > "  # S0101
EDUCATION_25_PLUS = (
    "AGE BY EDUCATIONAL ATTAINMENT > Population 25 years and over"  # S1501
)
EDUCATION_18_24 = "AGE BY EDUCATIONAL ATTAINMENT > Population 18 to 24 years"  # S1501
RACE_BY_EDUCATION = (
    "RACE AND HISPANIC OR LATINO ORIGIN BY EDUCATIONAL ATTAINMENT > "  # S1501
)


def to_number(x):
    """A Census table cell as a number.

    Args:
        x: The cell's text, e.g. '1,234', '5.1%' or '±0.1'.

    Returns:
        The number as a float; NaN for a missing marker ('(X)', '*****', '', ...).
    """
    s = str(x).strip().replace(",", "").replace("±", "").replace("%", "")
    if s in ("", "(X)", "*****", "-", "N", "**", "***"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def load_census_table(path):
    """Read a data.census.gov CSV, its rows indexed by their label path.

    data.census.gov indents labels with no-break spaces (U+00A0), four per level; the path
    (e.g. 'Total population > AGE > 25 to 29 years') disambiguates repeated leaf labels.

    Args:
        path: The table's CSV.

    Returns:
        The table as text, indexed by label path, without the label column.
    """
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    label_col = df.columns[0]
    stack, paths = [], []
    for raw in df[label_col]:
        raw = raw.replace("\u00a0", " ")
        indent = (len(raw) - len(raw.lstrip(" "))) // 4
        stack = stack[:indent] + [raw.strip()]
        paths.append(" > ".join(stack))
    df.index = paths
    return df.drop(columns=[label_col])


def get(df, path, col):
    """One cell of a Census table, as a number.

    Args:
        df: A table from load_census_table.
        path: The row's label path.
        col: The column.

    Returns:
        to_number of the cell.

    Raises:
        KeyError: If the row is not in the table.
    """
    if path not in df.index:
        raise KeyError(f"Row not found: {path!r}. First rows: {list(df.index)[:40]}")
    return to_number(df.loc[path, col])


# ----------------------------------------------------------------- benchmarks
def census_age_sex(path):
    """The age and sex distributions of US adults 18+ (table S0101).

    Args:
        path: The S0101 CSV.

    Returns:
        (age, sex, adults): {survey age category: %} and {"Male"/"Female": %} of adults
        18+, and the number of adults 18+.
    """
    df = load_census_table(path)
    adults_row = f"{TOTAL_POPULATION}SELECTED AGE CATEGORIES > 18 years and over"
    counts = {
        lab: sum(get(df, TOTAL_POPULATION + r, TOTAL) for r in rows)
        for lab, rows in AGE_TO_CENSUS.items()
    }
    adults = get(df, adults_row, TOTAL)
    assert abs(sum(counts.values()) - adults) < 1, (
        "age bins do not sum to the 18+ total"
    )
    age = {k: 100 * v / adults for k, v in counts.items()}
    male = get(df, adults_row, MALE)
    female = get(df, adults_row, FEMALE)
    sex = {
        "Male": 100 * male / (male + female),
        "Female": 100 * female / (male + female),
    }
    return age, sex, adults


def census_s1501(path):
    """The education and race distributions of US adults (table S1501).

    Args:
        path: The S1501 CSV.

    Returns:
        (edu, race, edu_18plus, pop25): {survey education category: %} and {survey race
        category: %} of adults 25+, {coarse education category: %} of adults 18+, and the
        number of adults 25+.
    """
    df = load_census_table(path)
    pop25 = get(df, EDUCATION_25_PLUS, TOTAL)

    edu_counts = {
        lab: sum(get(df, f"{EDUCATION_25_PLUS} > {r}", TOTAL) for r in rows)
        for lab, rows in EDU_TO_CENSUS.items()
    }
    assert abs(sum(edu_counts.values()) - pop25) < 1, (
        "education rows do not sum to the 25+ total"
    )
    edu = {k: 100 * v / pop25 for k, v in edu_counts.items()}

    race_counts = {
        lab: get(df, RACE_BY_EDUCATION + rows[0], TOTAL)
        for lab, rows in RACE_TO_CENSUS.items()
    }
    assert abs(sum(race_counts.values()) - pop25) < 1, (
        "race rows do not sum to the 25+ total"
    )
    race = {k: 100 * v / pop25 for k, v in race_counts.items()}

    pop18_24 = get(df, EDUCATION_18_24, TOTAL)
    coarse18_24 = {
        c: get(df, f"{EDUCATION_18_24} > {c}", TOTAL)
        for c in [
            "Less than high school graduate",
            "High school graduate (includes equivalency)",
            "Some college or associate's degree",
            "Bachelor's degree or higher",
        ]
    }
    coarse25 = {c: 0.0 for c in coarse18_24}
    for label, category in EDU_COARSE.items():
        coarse25[category] += edu_counts[label]
    edu_18plus = {
        c: 100 * (coarse18_24[c] + coarse25[c]) / (pop18_24 + pop25)
        for c in coarse18_24
    }
    return edu, race, edu_18plus, pop25
