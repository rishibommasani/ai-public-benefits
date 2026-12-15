"""Comparing chatbots: users compared by their most-used chatbot.

Descriptives use the core sample (n = 1,853): a share, mean or test is over those asked its
question who gave a valid answer (the shared rule, utils/recode.py: a refusal is an answer;
a blank, or an answer failing a quality check, is counted in n_missing; effects: 1,850
positive, 1,841 negative; benefits index: 1,757); models use the regression sample
(n = 1,707). The chatbot test is a joint Wald test of Gemini and Claude vs ChatGPT
(2 df, focal_*), with the other-chatbot indicator added (3 df, all_*) as a robustness check;
Grok (29 users) and Meta AI (36) are too few to compare one by one and are pooled with Other
in the main specification's chatbot fixed effects.
Standard errors follow the shared rule (utils/stats.py): logits robust (sandwich), OLS HC3
with t; q-values are BH within each analysis (usage, users, use cases, benefits).

Outputs (--out-dir, default outputs/), in results/developers/: one CSV per table and figure
(chatbot_sizes, chatbot_power, profile_by_chatbot, adoption_funnel, multihoming_by_chatbot,
use_cases_by_chatbot, use_cases_correlations, effects_by_chatbot, homing_reasons,
themes_by_chatbot, coding_outside_computer, usage_r2, users_odds_ratios, estimates,
benefits_successive_controls, benefits_regression, benefits_shapley_r2,
benefits_subgroup_means, benefits_subgroup_ranges), from which
aibenefits/report/figures/developers.py draws the figures and
aibenefits/report/latex_tables/developers.py writes the tables; and
numbers_compare_chatbots.csv, the numbers the text quotes that no results CSV holds (the
quoted_numbers section), which aibenefits/report/latex_macros/developers.py formats as LaTeX
macros.
"""

import argparse
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from aibenefits.analysis.developers.data import (
    CHATBOT_KEY_BY_NAME,
    DEV_ALL,
    DEV_MAIN,
    recode,
)
from aibenefits.analysis.developers.themes import code_themes, themes_by_chatbot
from aibenefits.analysis.utils.recode import (
    BENEFIT_KEYS,
    CHATBOT_FIXED_EFFECTS,
    DEMOGRAPHIC_LABELS,
    DEMOGRAPHICS,
    DOMAIN_INDICATORS,
    DOMAIN_KEYS,
    DOMAIN_LABELS,
    HARM_KEYS,
    LEVELS,
    MAIN_SPECIFICATION,
    SUBSTITUTE_KEYS,
    USAGE,
    dummy_columns,
)
from aibenefits.analysis.utils.results import (
    ESTIMATE_KEYS,
    crosstab,
    not_estimable_note,
    numbers_table,
    prefixed,
    set_aside_note,
    term_estimate,
)
from aibenefits.analysis.utils.stats import (
    add_q,
    blocks_of,
    contingency_test,
    design,
    fit_model,
    r_squared,
    rank_test,
    shapley_owen,
    standardize,
    wald_joint,
)
from aibenefits.config import OUTPUTS, PROCESSED

# The chatbot contrasts of the main test (vs ChatGPT), and their names
FOCAL = [f"chatbot={name}" for name in DEV_MAIN[1:]]
DEVNAME = {t: t.split("=")[1] for t in FOCAL}
PROFILE_SHARES = {
    "Age 18-34": "age_u35",
    "Age 55+": "age=55+",
    "Male": "gender=Male",
    "Bachelor's+": "ba_plus",
    "Income $100k+": "income=100k+",
    "Black": "black_first",
    "Hispanic": "hispanic",
    "Republican": "party=Republican",
    "Democrat": "democrat",
    "Computer occupation": "computer_occ",
    "Using chatbots 2+ years": "tenure_2y",
    "Uses daily or more": "daily",
    "Multiple times a day": "multi_daily",
    "3+ hours a week": "h3plus",
    "Regularly uses a second chatbot": "second_chatbot",
    "Pays personally": "pays_personally",
    "Has paid access (any payer)": "paid_access",
    "Employer pays": "employer_pays",
    "Uses it for work": "work_use",
    "Uses it for work frequently": "work_freq",
    "Uses it outside work frequently": "personal_freq",
    "Net positive for them today": "positive_now",
    "Expects net positive in 3 years": "positive_future",
}
PROFILE_MEANS = {
    "Chatbots used in past month": "n_chatbots",
    "Personal-use domains (of 10)": "n_domains",
    "Positive effects (of 8)": "n_benefits",  # per-question validity, not b1's joint one
    "Negative effects (of 11)": "n_harms",
    "Usefulness, mean (0-4)": "b2",
    "Benefits index (CBI)": "cbi",
    "Sentiment today (-2 to +2)": "sent_now",
    "Sentiment in 3 years (-2 to +2)": "sent_future",
    "Hours per week (bin midpoints)": "hours_wk",
}
USAGE_OUTCOMES = [
    ("Uses chatbots daily or more", "daily", "logit"),
    ("Multiple times a day", "multi_daily", "logit"),
    ("Uses chatbots 3+ hours a week", "h3plus", "logit"),
    ("Has used chatbots 2+ years", "tenure_2y", "logit"),
    ("Uses it for work", "work_use", "logit"),
    ("Uses it frequently for work", "work_freq", "logit"),
    ("Regularly uses a second chatbot", "second_chatbot", "logit"),
    ("Pays personally", "pays_personally", "logit"),
    ("Paid access (any chatbot)", "paid", "logit"),
    ("Personal-use domains (count)", "n_domains", "ols"),
    ("Chatbots used in past month (count)", "n_chatbots", "ols"),
    ("Weekly time (ordinal)", "weekly_time", "ols"),
    ("Tenure (ordinal)", "dur_ord", "ols"),
]
THEMES = [
    ("Information lookup", "personal_text", "info_search"),
    ("Personal advice", "personal_text", "personal_advice"),
    ("Health", "personal_text", "health"),
    ("Cooking and meal planning", "personal_text", "cooking"),
    ("Writing and communication (work)", "work_text", "writing_comm"),
    ("Coding (work)", "work_text", "coding"),
]
BENEFIT_OUTCOMES = [
    ("CBI (SD)", "cbi_z", "ols"),
    ("Positive effects (count of 8)", "b1", "ols"),
    ("Usefulness (0-4)", "b2", "ols"),
    ("Negative effects (count of 11)", "h", "ols"),
    ("Chatbot use currently net positive", "positive_now", "logit"),
]
SUBSTITUTION_OUTCOMES = [
    ("Substitution: share replacing a market input", "share_market"),
    ("Substitution: share replacing a professional", "share_prof"),
    ("Substitution: share replacing own effort", "share_alone"),
    ("Substitution: share new activity", "share_new"),
]
# Columns (1)-(3) of the main benefits-index regression table
SPEC = {
    1: DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS,
    2: DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS + USAGE,
    3: MAIN_SPECIFICATION,
}
# The benefits regression table's columns: (label, outcome, specification)
BENEFIT_TABLE = [
    ("CBI (SD)", "cbi_z", 1),
    ("CBI (SD)", "cbi_z", 2),
    ("CBI (SD)", "cbi_z", 3),
    ("Positive effects (0-8)", "b1", 2),
    ("Usefulness (0-4)", "b2", 2),
    ("Harms (0-11)", "h", 2),
]
# The estimates.csv outcome of each benefits regression table outcome (for its q-value)
BENEFIT_TABLE_OUTCOMES = {
    "cbi_z": "CBI (SD)",
    "b1": "Positive effects (count of 8)",
    "b2": "Usefulness (0-4)",
    "h": "Negative effects (count of 11)",
}
# Multinomial predictors (who uses each chatbot): {label: the terms tested jointly}
PREDICTORS = {
    **{
        label: blocks_of(DEMOGRAPHICS)[variable]
        for variable, label in DEMOGRAPHIC_LABELS.items()
    },
    "Computer occupation": ["computer_occ"],
}
# Shapley-Owen blocks (column 3) and the outcomes decomposed
VARIANCE_BLOCKS = {
    "Chatbot": CHATBOT_FIXED_EFFECTS,
    "Demographics": DEMOGRAPHICS,
    "Usage": USAGE,
    "Use cases": DOMAIN_INDICATORS,
}
VARIANCE_OUTCOMES = [
    ("Benefits index", "cbi"),
    ("Positive effects", "b1"),
    ("Usefulness", "b2"),
    ("Negative effects", "h"),
    ("Current net sentiment", "sent_now"),
    ("Expected sentiment (3 years)", "sent_future"),
]


# ---------------------------------------------------------------- shared
def by_chatbot(df, column):
    """The mean of a column for each of the three chatbots.

    Args:
        df: Respondents with chatbot.
        column: The column averaged.

    Returns:
        {chatbot: mean} for DEV_MAIN.
    """
    return {g: df.loc[df["chatbot"] == g, column].mean() for g in DEV_MAIN}


def chatbot_tests(fit):
    """The Wald tests of the most-used chatbot in a fit: the focal (2-df) and all-level test.

    Args:
        fit: A fit from stats.fit_model with the chatbot terms.

    Returns:
        A dict: focal_statistic, focal_df and focal_p (Gemini and Claude vs ChatGPT),
        then all_statistic, all_df and all_p (every chatbot level in the fit).
    """
    terms = [t for t in CHATBOT_FIXED_EFFECTS if t in fit.params.index]
    keys = ("statistic", "df", "p")
    return {
        **prefixed(
            dict(zip(keys, wald_joint(fit, [t for t in terms if t in FOCAL]))), "focal"
        ),
        **prefixed(dict(zip(keys, wald_joint(fit, terms))), "all"),
    }


def chatbot_row(analysis, outcome, kind, fit, set_aside, extra):
    """One row of estimates.csv: the chatbot tests and each focal contrast vs ChatGPT.

    A chatbot set aside for separation is "not estimable": NaN estimates, left out of the
    Wald tests (whose df say so), and named in the note with any control level set aside.

    Args:
        analysis: The analysis family (usage, use_cases, benefits).
        outcome: The outcome's label.
        kind: "ols" or "logit".
        fit: The fit (stats.fit_model).
        set_aside: Its set-aside records.
        extra: Further columns (the group means or shares).

    Returns:
        A dict: analysis, outcome, kind, n, the chatbot_tests columns, n_set_aside, note,
        and for each focal contrast t, {t}_estimate, {t}_se, {t}_ci_lo, {t}_ci_hi and {t}_p
        (with {t}_min_cell and {t}_is_sparse for a logit), then extra.
    """
    reported = [
        {"note": f"{r['term']} {not_estimable_note(r)}"}
        for r in set_aside
        if r["reported"]
    ]
    row = {
        "analysis": analysis,
        "outcome": outcome,
        "kind": kind,
        "n": int(fit.nobs),
        **chatbot_tests(fit),
        "n_set_aside": sum(r["n"] for r in set_aside),
        "note": set_aside_note(set_aside, reported),
    }
    for t in FOCAL:
        if t in fit.params.index or any(r["term"] == t for r in set_aside):
            estimate = term_estimate(fit, t, set_aside)
            keys = ESTIMATE_KEYS + (
                ("min_cell", "is_sparse") if kind == "logit" else ()
            )
            row.update(prefixed(estimate, t, keys))
    return {**row, **extra}


# ---------------------------------------------------------------- descriptives
def chatbot_sizes(a):
    """The number of respondents by most-used chatbot, and in all.

    Args:
        a: The descriptive sample.

    Returns:
        A DataFrame: dev and n.
    """
    rows = [{"dev": g, "n": int((a["chatbot"] == g).sum())} for g in DEV_ALL]
    return pd.DataFrame(rows + [{"dev": "All", "n": len(a)}])


def chatbot_power(s):
    """The models' respondents by most-used chatbot, and the CBI difference detectable with 80% power.

    Args:
        s: The regression sample.

    Returns:
        A DataFrame: dev, n, and mde_sd, the CBI difference from ChatGPT users detectable at
        the 5% level with 80% power (SD; Gemini and Claude only).
    """
    n = s["chatbot"].value_counts()
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    rows = [
        {
            "dev": g,
            "n": int(n.get(g, 0)),
            "mde_sd": z * np.sqrt(1 / n["ChatGPT"] + 1 / n[g])
            if g in DEV_MAIN[1:]
            else np.nan,
        }
        for g in DEV_ALL
    ]
    return pd.DataFrame(rows + [{"dev": "All", "n": len(s), "mde_sd": np.nan}])


def profile(a):
    """Profile: shares and means by chatbot.

    A share or mean is over the valid answers of those asked (n_{g}; n_missing counts the
    blank answers among them). The shared count-table test (shares; utils/stats.py
    contingency_test) or Kruskal-Wallis (means) across the three, over the same answers; BH
    over all rows.

    Args:
        a: The descriptive sample.

    Returns:
        A DataFrame: measure, variable, type, each group's mean and n_{group}, n_missing
        (shares), p and q.
    """
    a4 = a[a["chatbot"].isin(DEV_MAIN)]
    rows = []
    for label, variable in {**PROFILE_SHARES, **PROFILE_MEANS}.items():
        share = label in PROFILE_SHARES
        row = {
            "measure": label,
            "variable": variable,
            "type": "share" if share else "mean",
        }
        # the payer of an "Other" chatbot was not asked
        asked = a[a["chatbot"] != "Other"] if variable == "employer_pays" else a
        for g in DEV_ALL + ["All"]:
            x = (
                asked[variable]
                if g == "All"
                else asked.loc[asked["chatbot"] == g, variable]
            )
            row[g] = x.mean()
            row[f"n_{g}"] = x.count()
        row["n_missing"] = int(asked[variable].isna().sum()) if share else np.nan
        sub = a4[[variable, "chatbot"]].dropna()
        if share:
            table = crosstab(sub["chatbot"], sub[variable], levels=None)
            row["p"] = contingency_test(table) if table.shape[1] == 2 else np.nan
        else:
            row["p"] = rank_test(
                *(sub.loc[sub["chatbot"] == g, variable] for g in DEV_MAIN)
            )
        rows.append(row)
    return add_q(pd.DataFrame(rows))


def adoption_funnel(a):
    """The share of the sample at each adoption stage, by named chatbot.

    Args:
        a: The descriptive sample.

    Returns:
        A DataFrame: dev, aware, tried, used_past_month, most_used, most_used_and_pays,
        most_given_pastmo, n (respondents who answered all three stages), n_missing, and
        n_most_used_and_pays (respondents).
    """
    rows = []
    for name, key in CHATBOT_KEY_BY_NAME.items():
        stages = a[[f"aware_{key}", f"tried_{key}", f"pastmo_{key}"]]
        aware, tried, past_month = stages.mean()
        most = (a["chatbot"] == name).mean()
        pays = (a["chatbot"] == name) & (a["pays_personally"] == 1)
        rows.append(
            {
                "dev": name,
                "aware": aware,
                "tried": tried,
                "used_past_month": past_month,
                "most_used": most,
                "most_used_and_pays": pays.mean(),
                "most_given_pastmo": most / past_month,
                "n": int(stages.notna().all(axis=1).sum()),
                "n_missing": int(stages.isna().any(axis=1).sum()),
                "n_most_used_and_pays": int(pays.sum()),
            }
        )
    return pd.DataFrame(rows)


def multihoming(a):
    """Regular second chatbot, 2+ chatbots in the past month, and the other chatbots used.

    Shares are over the group's valid answers (n: the respondents who answered them all;
    n_missing counts the rest).

    Args:
        a: The descriptive sample.

    Returns:
        A DataFrame with one row per chatbot and All.
    """
    rows = []
    for g in DEV_MAIN + ["All"]:
        d = a if g == "All" else a[a["chatbot"] == g]
        answers = d[["second_chatbot", "n_chatbots"]]
        row = {
            "dev": g,
            "n": int(answers.notna().all(axis=1).sum()),
            "n_missing": int(answers.isna().any(axis=1).sum()),
            "regular_second": d["second_chatbot"].mean(),
            "two_plus_past_month": (d["n_chatbots"] >= 2)
            .where(d["n_chatbots"].notna())
            .mean(),
        }
        for other, key in CHATBOT_KEY_BY_NAME.items():
            if other != g:
                row[f"used_{key}"] = d[f"pastmo_{key}"].mean()
        either = d[["pastmo_chatgpt", "pastmo_gemini"]].max(axis=1)
        row["used_chatgpt_or_gemini"] = either.mean()
        row["used_chatgpt_or_gemini_if_regular_second"] = either[
            d["second_chatbot"] == 1
        ].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def use_cases(a):
    """The share using each domain by chatbot; the shared count-table test across the three, BH.

    Args:
        a: The descriptive sample.

    Returns:
        A DataFrame: domain, share_{group} and n_{group}, n_missing (the blanks), p and q.
    """
    a4 = a[a["chatbot"].isin(DEV_MAIN)]
    rows = []
    for key, label in DOMAIN_LABELS.items():
        row = {"domain": label}
        for g in DEV_ALL + ["All"]:
            x = (a if g == "All" else a[a["chatbot"] == g])[f"use_{key}"]
            row[f"share_{g}"] = x.mean()
            row[f"n_{g}"] = x.count()
        row["n_missing"] = int(a[f"use_{key}"].isna().sum())
        row["p"] = contingency_test(
            crosstab(a4["chatbot"], a4[f"use_{key}"], levels=None)
        )
        rows.append(row)
    return add_q(pd.DataFrame(rows))


def use_case_correlations(domains):
    """The correlation of the domain shares between each two of the three chatbots.

    Args:
        domains: use_cases().

    Returns:
        A DataFrame: dev_a, dev_b and corr, one row per pair.
    """
    rows = [
        {
            "dev_a": g,
            "dev_b": h,
            "corr": domains[f"share_{g}"].corr(domains[f"share_{h}"]),
        }
        for g, h in combinations(DEV_MAIN, 2)
    ]
    return pd.DataFrame(rows)


def effects(a):
    """The share reporting each positive and negative effect, by chatbot; count-table test, BH.

    Shares and tests are over the valid answers (n_missing counts the blank answers and
    those failing a quality check).

    Args:
        a: The descriptive sample.

    Returns:
        A DataFrame: kind, item, each group's share and n_{group}, n_missing, p and q.
    """
    a4 = a[a["chatbot"].isin(DEV_MAIN)]
    items = [("positive", key, f"benefit_{key}") for key in BENEFIT_KEYS.values()]
    items += [("negative", key, f"harm_{key}") for key in HARM_KEYS.values()]
    rows = []
    for kind, key, variable in items:
        row = {"kind": kind, "item": key}
        for g in DEV_ALL + ["All"]:
            x = (a if g == "All" else a[a["chatbot"] == g])[variable]
            row[g] = x.mean()
            row[f"n_{g}"] = x.count()
        row["n_missing"] = int(a[variable].isna().sum())
        row["p"] = contingency_test(crosstab(a4["chatbot"], a4[variable], levels=None))
        rows.append(row)
    return add_q(pd.DataFrame(rows))


def homing_reasons(a):
    """Reasons for using one chatbot (r1_) or two (r2_), by chatbot; count-table test, BH.

    Shares are over the valid answers of those asked (r1_ if the respondent has no regular
    second chatbot, r2_ if they do; n_missing counts the blanks).

    Args:
        a: The descriptive sample.

    Returns:
        A DataFrame: reason, each group's share and n_{group}, n_missing, p and q.
    """
    a4 = a[a["chatbot"].isin(DEV_MAIN)]
    rows = []
    for variable in [c for c in a.columns if c.startswith(("r1_", "r2_"))]:
        row = {"reason": variable}
        asked = a[a["second_chatbot"] == (1 if variable.startswith("r2_") else 0)]
        for g in DEV_ALL + ["All"]:
            d = asked if g == "All" else asked[asked["chatbot"] == g]
            row[g] = d[variable].mean()
            row[f"n_{g}"] = d[variable].count()
        row["n_missing"] = int(asked[variable].isna().sum())
        sub = a4[["chatbot", variable]].dropna()
        table = crosstab(sub["chatbot"], sub[variable], levels=None)
        row["p"] = contingency_test(table) if table.shape[1] == 2 else np.nan
        rows.append(row)
    return add_q(pd.DataFrame(rows))


def coding_outside_computer(a):
    """The coding theme at work outside computer occupations, among Claude and ChatGPT users.

    Args:
        a: The descriptive sample, with the theme codes.

    Returns:
        A DataFrame: dev, share (of the substantive work answers outside computer
        occupations coded as coding) and n (those answers).
    """
    work = (a["work_text_status"] == "substantive") & (a["computer_occ"] == 0)
    rows = []
    for g in ["Claude", "ChatGPT"]:
        codes = a.loc[work & (a["chatbot"] == g), "work_text__coding"]
        rows.append({"dev": g, "share": codes.mean(), "n": len(codes)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- usage
def usage_models(s):
    """Each usage measure on chatbot + demographics, and the R^2 of each block alone.

    Args:
        s: The regression sample.

    Returns:
        (rows of estimates.csv, a DataFrame: measure, variable, r2_dev, r2_dev_no_claude, r2_demo).
    """
    rows, r2 = [], []
    not_claude = s[s["chatbot"] != "Claude"]
    for label, outcome, kind in USAGE_OUTCOMES:
        y, X = design(s[outcome], s, DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS)
        fit, set_aside = fit_model(kind, y, X, report=CHATBOT_FIXED_EFFECTS)
        means = prefixed(by_chatbot(s, outcome), "mean")
        rows.append(chatbot_row("usage", label, kind, fit, set_aside, means))
        r2.append(
            {
                "measure": label,
                "variable": outcome,
                "r2_dev": r_squared(s[outcome], s, CHATBOT_FIXED_EFFECTS),
                "r2_dev_no_claude": r_squared(
                    not_claude[outcome],
                    not_claude,
                    [c for c in CHATBOT_FIXED_EFFECTS if c != "chatbot=Claude"],
                ),
                "r2_demo": r_squared(s[outcome], s, DEMOGRAPHICS),
            }
        )
    return rows, pd.DataFrame(r2)


# ---------------------------------------------------------------- who uses each chatbot
def users_models(s):
    """Multinomial logit of the most-used chatbot (ChatGPT, Gemini, Claude) on demographics.

    Each predictor gets a Wald test of its coefficients in the two equations (vs ChatGPT).

    Args:
        s: The regression sample.

    Returns:
        (rows, odds_ratios): rows of estimates.csv (analysis, outcome, kind, n,
        focal_statistic, focal_df, focal_p, and "{chatbot}:{term}": the odds ratio, its CI and
        p as text), and a DataFrame of every term's odds ratio vs ChatGPT: dev, term, estimate,
        ci_lo, ci_hi and p.
    """
    three = s[s["chatbot"].isin(DEV_MAIN)]
    data = three[DEMOGRAPHICS + ["computer_occ"]].astype(float)
    y, X = design(
        three["chatbot"].map({g: i for i, g in enumerate(DEV_MAIN)}),
        data,
        list(data),
    )
    fit, _ = fit_model(
        "mnlogit", y, X, label="multinomial logit of the most-used chatbot"
    )
    params, cov, ci = fit.params, fit.cov_params(), fit.conf_int()
    equations = {e: g for e, g in enumerate(DEV_MAIN) if e}
    odds_ratios = pd.DataFrame(
        [
            {
                "dev": g,
                "term": t,
                "estimate": np.exp(params.loc[t, e - 1]),
                "ci_lo": np.exp(ci.loc[(str(e), t)].iloc[0]),
                "ci_hi": np.exp(ci.loc[(str(e), t)].iloc[1]),
                "p": fit.pvalues.loc[t, e - 1],
            }
            for e, g in equations.items()
            for t in params.index
            if t != "const"
        ]
    )
    rows = []
    for name, terms in PREDICTORS.items():
        terms = [t for t in terms if t in params.index]
        wanted = {(str(e), t) for e in equations for t in terms}
        keep = [i for i, k in enumerate(cov.index) if (str(k[0]), k[1]) in wanted]
        order = [(str(k[0]), k[1]) for k in cov.index[keep]]
        b = np.array([params.loc[t, int(e) - 1] for e, t in order])
        V = cov.values[np.ix_(keep, keep)]
        statistic = float(b @ np.linalg.pinv(V) @ b)
        row = {
            "analysis": "users",
            "outcome": f"Chatbot by {name}",
            "kind": "mnlogit",
            "n": int(fit.nobs),
            "focal_statistic": statistic,
            "focal_df": len(b),
            "focal_p": float(stats.chi2.sf(statistic, len(b))),
        }
        for g in equations.values():
            for t in terms:
                o = odds_ratios[
                    (odds_ratios["dev"] == g) & (odds_ratios["term"] == t)
                ].iloc[0]
                row[f"{g}:{t}"] = (
                    f"{o.estimate:.2f} [{o.ci_lo:.2f}, {o.ci_hi:.2f}] p={o.p:.3f}"
                )
        rows.append(row)
    return rows, odds_ratios


# ---------------------------------------------------------------- use cases
def use_cases_models(s):
    """Each domain and open-ended theme on chatbot + controls (logits).

    A theme is modeled among the substantive answers to its question.

    Args:
        s: The regression sample, with the theme codes.

    Returns:
        Rows of estimates.csv.
    """
    rows = []
    for key in DOMAIN_KEYS.values():
        y, X = design(s[f"use_{key}"], s, DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS + USAGE)
        fit, set_aside = fit_model("logit", y, X, report=CHATBOT_FIXED_EFFECTS)
        shares = prefixed(by_chatbot(s, f"use_{key}"), "share")
        rows.append(
            chatbot_row("use_cases", f"Domain: {key}", "logit", fit, set_aside, shares)
        )
    for label, field, theme in THEMES:
        outcome = f"{field}__{theme}"
        d = s[s[f"{field}_status"] == "substantive"]
        y, X = design(
            d[outcome], d, DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS + ["computer_occ"]
        )
        fit, set_aside = fit_model("logit", y, X, report=CHATBOT_FIXED_EFFECTS)
        shares = prefixed(by_chatbot(d, outcome), "share")
        rows.append(
            chatbot_row("use_cases", f"Theme: {label}", "logit", fit, set_aside, shares)
        )
    return rows


# ---------------------------------------------------------------- benefits and harms
def successive_controls(s):
    """Focal contrasts in CBI, usefulness and incorrect info as the controls are added.

    Specification 0 is the chatbot alone; 1-3 are the main table's columns.

    Args:
        s: The regression sample.

    Returns:
        A DataFrame: outcome, spec, dev, estimate, ci_lo, ci_hi, p (nominal), n and note.
    """
    rows = []
    specifications = {0: CHATBOT_FIXED_EFFECTS, **SPEC}
    for outcome, column, kind in [
        ("CBI (SD)", "cbi_z", "ols"),
        ("Usefulness (0-4)", "b2", "ols"),
        ("Incorrect information (aOR)", "harm_incorrect_info", "logit"),
    ]:
        for k, regressors in specifications.items():
            y, X = design(s[column], s, regressors)
            fit, set_aside = fit_model(kind, y, X, report=CHATBOT_FIXED_EFFECTS)
            for t in FOCAL:
                if t in fit.params.index or any(r["term"] == t for r in set_aside):
                    estimate = term_estimate(fit, t, set_aside)
                    rows.append(
                        {
                            "outcome": outcome,
                            "spec": k,
                            "dev": DEVNAME[t],
                            **{
                                key: estimate[key]
                                for key in ("estimate", "ci_lo", "ci_hi", "p")
                            },
                            "n": int(fit.nobs),
                            "note": estimate.get("note", ""),
                        }
                    )
    return pd.DataFrame(rows)


def product_vs_user(s):
    """Incorrect info: the product, or who adopts it? Two logits (separation: the shared rule, utils/stats.py).

    Args:
        s: The regression sample.

    Returns:
        Two rows of estimates.csv: the odds ratio of having tried Claude among non-Claude
        users, and of Claude being the most-used chatbot among past-month Claude users
        (estimate, ci_lo, ci_hi, focal_p, focal_df), with the two groups' shares.

    Raises:
        RuntimeError: If the tested term separates the outcome.
    """
    s = s.assign(claude_primary=(s["chatbot"] == "Claude").astype(float))
    is_claude = s["chatbot"] == "Claude"
    # the column (2) controls without the tested chatbot and n_chatbots, which counts any
    # past-month use of Claude itself
    controls = [
        t
        for t in DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS + USAGE
        if t not in ("chatbot=Claude", "n_chatbots")
    ]
    comparisons = [
        (
            "Product vs user: tried Claude (non-Claude users)",
            s[~is_claude],
            "tried_claude",
            controls + ["tried_claude"],
            ("share_tried", "share_not"),
        ),
        (
            "Product vs user: Claude vs other past-month Claude users",
            s[is_claude | (s["pastmo_claude"] == 1)],
            "claude_primary",
            DEMOGRAPHICS + USAGE + ["claude_primary"],
            ("share_claude", "share_other"),
        ),
    ]
    rows = []
    for outcome, d, term, regressors, (share_in, share_out) in comparisons:
        y, X = design(d["harm_incorrect_info"], d, regressors)
        fit, set_aside = fit_model("logit", y, X, report=[term])
        if term not in fit.params.index:
            raise RuntimeError(f"product vs user: {term} separates harm_incorrect_info")
        estimate = term_estimate(fit, term, set_aside)
        rows.append(
            {
                "analysis": "benefits",
                "outcome": outcome,
                "kind": "logit",
                "n": int(fit.nobs),
                "focal_p": estimate["p"],
                "focal_df": 1,
                **{key: estimate[key] for key in ("estimate", "ci_lo", "ci_hi")},
                share_in: d.loc[d[term] == 1, "harm_incorrect_info"].mean(),
                share_out: d.loc[d[term] != 1, "harm_incorrect_info"].mean(),
            }
        )
    return rows


def substitution_share(s, answered, alternatives):
    """The share of a respondent's answered domains where AI replaces one of alternatives.

    Args:
        s: The regression sample.
        answered: {domain key: whether the respondent answered its substitution question}.
        alternatives: SUBSTITUTE_KEYS values.

    Returns:
        A Series on s's index; NaN for a respondent who answered none.
    """
    hits = sum(
        (
            answered[key]
            & s[[f"sub_{alt}_{key}" for alt in alternatives]].eq(1).any(axis=1)
        ).astype(int)
        for key in DOMAIN_KEYS.values()
    )
    n_answered = sum(answered[key].astype(int) for key in DOMAIN_KEYS.values())
    return hits / n_answered.replace(0, np.nan)


def substitution_shares(s):
    """The substitution measures: shares of the answered domains by what AI replaces.

    A domain is answered if the respondent uses it and ticked an alternative for it.

    Args:
        s: The regression sample.

    Returns:
        A DataFrame on s's index: n_sub_domains, share_market (a professional or paid
        product), share_prof, share_alone (own effort) and share_new (a new activity).
    """
    answered = {
        key: (s[f"use_{key}"] == 1)
        & (
            s[[f"sub_{alt}_{key}" for alt in SUBSTITUTE_KEYS.values()]]
            .fillna(0)
            .sum(axis=1)
            > 0
        )
        for key in DOMAIN_KEYS.values()
    }
    share = partial(substitution_share, s, answered)
    return pd.DataFrame(
        {
            "n_sub_domains": sum(
                answered[key].astype(int) for key in DOMAIN_KEYS.values()
            ),
            "share_market": share(["professional", "paid_product"]),
            "share_prof": share(["professional"]),
            "share_alone": share(["own_effort"]),
            "share_new": share(["new_activity"]),
        },
        index=s.index,
    )


def benefits_models(s):
    """Benefits, effects, product vs user and substitution on chatbot + column (2) controls.

    Args:
        s: The regression sample.

    Returns:
        Rows of estimates.csv.
    """
    rows = []
    for label, outcome, kind in BENEFIT_OUTCOMES:
        y, X = design(s[outcome], s, SPEC[2])
        fit, set_aside = fit_model(kind, y, X, report=CHATBOT_FIXED_EFFECTS)
        rows.append(
            chatbot_row(
                "benefits",
                label,
                kind,
                fit,
                set_aside,
                prefixed(by_chatbot(s, outcome), "mean"),
            )
        )
    for outcome in [c for c in s.columns if c.startswith(("benefit_", "harm_"))]:
        y, X = design(s[outcome], s, SPEC[2])
        fit, set_aside = fit_model("logit", y, X, report=CHATBOT_FIXED_EFFECTS)
        shares = prefixed(by_chatbot(s, outcome), "share")
        rows.append(
            chatbot_row("benefits", f"Item: {outcome}", "logit", fit, set_aside, shares)
        )
    rows += product_vs_user(s)
    d = pd.concat([s, substitution_shares(s)], axis=1)
    d = d[d["n_sub_domains"] > 0]
    for label, outcome in SUBSTITUTION_OUTCOMES:
        y, X = design(d[outcome], d, SPEC[2])
        fit, set_aside = fit_model("ols", y, X)
        rows.append(
            chatbot_row(
                "benefits",
                label,
                "ols",
                fit,
                set_aside,
                prefixed(by_chatbot(d, outcome), "mean"),
            )
        )
    return rows


def estimates(rows):
    """The model rows as one table, with BH q-values within each analysis.

    Args:
        rows: Rows of estimates.csv.

    Returns:
        A DataFrame with focal_q (of the focal tests: the 3-df chatbot tests, the users
        model's per-predictor tests and the 1-df product-vs-user tests) and all_q (of the
        5-df tests; a test with no 5-df version enters with its focal p).
    """
    table = add_q(pd.DataFrame(rows), "focal_p", by="analysis", name="focal_q")
    all_or_focal = table["all_p"].where(table["all_p"].notna(), table["focal_p"])
    return add_q(
        table.assign(all_or_focal=all_or_focal),
        "all_or_focal",
        by="analysis",
        name="all_q",
    ).drop(columns="all_or_focal")


def benefit_table(s, estimates_table):
    """Benefits regression table: CBI under specifications (1)-(3), components under (2).

    Args:
        s: The regression sample.
        estimates_table: estimates(), for the q-values of the column (2) tests.

    Returns:
        A DataFrame: col, outcome, variable, spec, n, r2, the chatbot_tests columns, each
        chatbot's {term}_estimate, {term}_se and {term}_p, and focal_q (column (2) only).
    """
    q = estimates_table[estimates_table["analysis"] == "benefits"].set_index("outcome")[
        "focal_q"
    ]
    rows = []
    for j, (label, outcome, k) in enumerate(BENEFIT_TABLE, start=1):
        y, X = design(s[outcome], s, SPEC[k])
        fit, _ = fit_model("ols", y, X)
        row = {
            "col": j,
            "outcome": label,
            "variable": outcome,
            "spec": k,
            "n": int(fit.nobs),
            "r2": fit.rsquared,
            **chatbot_tests(fit),
        }
        for t in CHATBOT_FIXED_EFFECTS:
            row.update(prefixed(term_estimate(fit, t), t, ("estimate", "se", "p")))
        row["focal_q"] = q.get(BENEFIT_TABLE_OUTCOMES[outcome]) if k == 2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- variance explained
def variance_decomposition(s):
    """Shapley-Owen R^2 shares of the column (3) blocks for each benefit outcome.

    Args:
        s: The regression sample.

    Returns:
        A DataFrame: outcome, block, shapley (its Shapley-Owen contribution to R^2, in R^2
        units), share_of_r2 (that contribution over r2_full), r2_full and n.
    """
    rows = []
    for label, outcome in VARIANCE_OUTCOMES:
        r2 = partial(r_squared, s[outcome], s)
        full = r2([column for block in VARIANCE_BLOCKS.values() for column in block])
        for block, value in shapley_owen(VARIANCE_BLOCKS, r2).items():
            rows.append(
                {
                    "outcome": label,
                    "block": block,
                    "shapley": value,
                    "share_of_r2": value / full,
                    "r2_full": full,
                    "n": len(s),
                }
            )
    return pd.DataFrame(rows)


def subgroup_means(a):
    """Mean standardized CBI by subgroup (no covariates), among respondents with an index.

    The index is standardized among them. Respondents missing a grouping variable (two
    leave education blank) are left out of that grouping only.

    Args:
        a: The descriptive sample.

    Returns:
        A DataFrame: grouping, level, mean and n.
    """
    a = a[a["cbi"].notna()]
    minutes = ["<15 min", "15–30 min", "30–60 min", "1–3 h", "3–5 h", "5+ h"]
    domains = a["n_domains"].clip(upper=6).astype(int)
    a = a.assign(
        cbi_z=standardize(a["cbi"]),
        time_lab=a["weekly_time"].map(dict(enumerate(minutes))),
        dom_bin=domains.map(
            lambda v: (
                "6+ domains" if v >= 6 else f"{v} domain" + ("s" if v != 1 else "")
            )
        ),
    )
    groupings = [
        ("Chatbot", "chatbot", DEV_MAIN),
        ("Age", "age", list(LEVELS["age"][1])),
        ("Education", "education", list(LEVELS["education"][1])),
        (
            "Personal-use domains",
            "dom_bin",
            ["1 domain", *(f"{k} domains" for k in range(2, 6)), "6+ domains"],
        ),
        ("Weekly chatbot time", "time_lab", minutes),
    ]
    rows = []
    for grouping, column, levels in groupings:
        for level in levels:
            v = a.loc[a[column] == level, "cbi_z"]
            rows.append(
                {
                    "grouping": grouping,
                    "level": level.replace("-", "–"),
                    "mean": v.mean(),
                    "n": len(v),
                }
            )
    return pd.DataFrame(rows)


def subgroup_ranges(means):
    """The lowest and highest subgroup of each grouping, and the range.

    Args:
        means: subgroup_means().

    Returns:
        A DataFrame: grouping, min_level, min_mean, max_level, max_mean and range_sd.
    """
    rows = []
    for grouping, d in means.groupby("grouping", sort=False):
        lo, hi = d.loc[d["mean"].idxmin()], d.loc[d["mean"].idxmax()]
        rows.append(
            {
                "grouping": grouping,
                "min_level": lo.level,
                "min_mean": lo["mean"],
                "max_level": hi.level,
                "max_mean": hi["mean"],
                "range_sd": hi["mean"] - lo["mean"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- numbers quoted in the text
# Values the manuscript quotes that no results CSV holds. Written to
# outputs/results/developers/numbers_compare_chatbots.csv;
# aibenefits/report/latex_macros/developers.py formats them as LaTeX macros. Nothing else in this
# file reads them.


def disagreeing_tests(estimates_table):
    """The chatbot tests whose 3-df and 5-df versions disagree at q < 0.05.

    Args:
        estimates_table: estimates().

    Returns:
        (differ, both): the disagreeing rows, and every row with both versions.
    """
    both = estimates_table[estimates_table["all_p"].notna()]
    return both[(both["focal_q"] < 0.05) != (both["all_q"] < 0.05)], both


def frequency_only_gap(s):
    """The Claude CBI gap with demographics and use frequency as the only controls (SD).

    Args:
        s: The regression sample.

    Returns:
        The coefficient.
    """
    y, X = design(
        s["cbi_z"], s, DEMOGRAPHICS + CHATBOT_FIXED_EFFECTS + dummy_columns("frequency")
    )
    fit, _ = fit_model("ols", y, X)  # frequency as the only usage control
    return fit.params["chatbot=Claude"]


def quoted_numbers(
    a,
    s,
    estimates_table,
    profiles,
    reasons,
    themes,
    usage_r2,
    breadth_usage,
    variance,
    correlations,
):
    """The numbers the text quotes that are not a cell of a results CSV.

    Descriptive statistics are on the core sample a; model outputs and model sample sizes on
    the regression sample s.

    Args:
        a: The descriptive sample, with the theme codes.
        s: The regression sample.
        estimates_table: estimates().
        profiles: profile().
        reasons: homing_reasons().
        themes: themes_by_chatbot().
        usage_r2: usage_models()'s R^2 table.
        breadth_usage: The R^2 of the number of personal-use domains on the usage block.
        variance: variance_decomposition().
        correlations: use_case_correlations().

    Returns:
        numbers_table(rows): one row per number (name, value, description), raw and unrounded.
    """
    rows = []
    three = profiles.set_index("measure")[DEV_MAIN]
    q = estimates_table.set_index("outcome")["focal_q"]

    # --- Samples
    other = a.loc[a["chatbot"] == "Other", "MOST_USED_CHATBOT_OTHER"]
    rows.append(
        (
            "other_copilot_n",
            int(other.str.contains("pilot", case=False, na=False).sum()),
            "core sample, most-used chatbot 'other', naming Microsoft Copilot",
        )
    )
    rows.append(
        (
            "less_than_hs_n",
            int(a["less_than_hs"].sum()),
            "core sample, less than high school (coded below bachelor's)",
        )
    )
    rows.append(
        (
            "computer_not_working_n",
            int(a["computer_not_working"].sum()),
            "core sample, not working but selected a computer occupation (coded 0)",
        )
    )

    # --- Usage intensity
    usage = usage_r2[
        ~usage_r2["variable"].isin(["pays_personally", "paid"])
    ]  # usage: not payment
    rows.append(
        (
            "usage_r2_chatbot_max",
            usage["r2_dev"].max(),
            "R^2 of a usage measure (not payment) on the most-used chatbot alone: highest",
        )
    )
    rows.append(
        (
            "usage_r2_chatbot_no_claude_max",
            usage["r2_dev_no_claude"].max(),
            "the same without Claude users",
        )
    )
    rows.append(
        (
            "usage_r2_demographics_min",
            usage["r2_demo"].min(),
            "R^2 of a usage measure (not payment) on demographics alone: lowest",
        )
    )
    rows.append(("usage_r2_demographics_max", usage["r2_demo"].max(), "highest"))
    rows.append(
        (
            "breadth_r2_usage",
            breadth_usage,
            "R^2 of the number of personal-use domains on usage alone",
        )
    )

    # --- User base
    users = estimates_table.loc[estimates_table["analysis"] == "users", "focal_q"]
    associated, not_associated = users[users < 0.05], users[users >= 0.05]
    rows.append(
        (
            "users_associated_n",
            len(associated),
            "multinomial logit: characteristics associated with the most-used chatbot (q < 0.05)",
        )
    )
    rows.append(("users_associated_q_max", associated.max(), "their highest q"))
    rows.append(
        (
            "users_not_associated_n",
            len(not_associated),
            "characteristics not associated (q >= 0.05)",
        )
    )
    rows.append(("users_not_associated_q_min", not_associated.min(), "their lowest q"))

    # --- Domains and themes
    corr = correlations["corr"]
    rows.append(
        (
            "domain_share_corr_min",
            corr.min(),
            "correlation of the domain shares between two chatbots: lowest",
        )
    )
    rows.append(("domain_share_corr_max", corr.max(), "highest"))
    domain_tests = estimates_table[
        estimates_table["outcome"].str.startswith("Domain: ")
    ]
    differ = domain_tests[domain_tests["focal_q"] < 0.05]
    rows.append(
        ("domains_differ_n", len(differ), "domains whose chatbot test has q < 0.05")
    )
    rows.append(
        (
            "domains_differ_all_n",
            int((differ["all_q"] < 0.05).sum()),
            "of which also q < 0.05 with other chatbots added",
        )
    )
    lookup = themes[(themes["theme"] == "info_search") & themes["dev"].isin(DEV_MAIN)][
        "share"
    ]
    rows.append(
        (
            "info_lookup_min_pct",
            100 * lookup.min(),
            "information lookup theme, share of substantive answers: lowest of the three chatbots (%)",
        )
    )
    rows.append(("info_lookup_max_pct", 100 * lookup.max(), "highest (%)"))

    # --- Effects
    for name, measure, scale, unit in [
        ("positive_effects_mean", "Positive effects (of 8)", 1, ""),
        ("net_positive", "Net positive for them today", 100, "_pct"),
        ("cbi_mean", "Benefits index (CBI)", 1, ""),
    ]:
        rows.append(
            (
                f"{name}_min{unit}",
                scale * three.loc[measure].min(),
                f"{measure}: lowest of the three chatbots",
            )
        )
        rows.append((f"{name}_max{unit}", scale * three.loc[measure].max(), "highest"))
    for block in VARIANCE_BLOCKS:
        shares = 100 * variance.loc[variance["block"] == block, "shapley"]
        key = block.lower().replace(" ", "_")
        rows.append(
            (
                f"shapley_{key}_min_pp",
                shares.min(),
                f"Shapley-Owen share of R^2 of {block}, over the benefit outcomes: lowest (pp)",
            )
        )
        rows.append((f"shapley_{key}_max_pp", shares.max(), "highest (pp)"))
    cbi = estimates_table.set_index("outcome").loc["CBI (SD)"]
    gaps = [cbi[f"{t}_estimate"] for t in FOCAL]
    rows.append(
        (
            "cbi_gap_min_sd",
            min(gaps),
            "adjusted CBI difference from ChatGPT users, column (2): lowest (SD)",
        )
    )
    rows.append(("cbi_gap_max_sd", max(gaps), "highest (SD)"))
    rows.append(
        (
            "substitution_q_min",
            q[[label for label, _ in SUBSTITUTION_OUTCOMES]].min(),
            "chatbot tests of the substitution measures: lowest q",
        )
    )
    rows.append(
        (
            "other_benefit_tests_q_min",
            q[["CBI (SD)", "Chatbot use currently net positive"]].min(),
            "chatbot tests of the index and of net positive sentiment: lowest q",
        )
    )
    differ, both = disagreeing_tests(estimates_table)
    rows.append(
        (
            "disagreeing_tests_n",
            len(differ),
            "chatbot tests whose 3-df and 5-df versions disagree at q < 0.05",
        )
    )
    rows.append(("chatbot_tests_n", len(both), "chatbot tests with both versions"))
    rows.append(
        (
            "claude_frequency_only_gap_sd",
            frequency_only_gap(s),
            "Claude CBI gap with demographics and use frequency only (SD)",
        )
    )

    # --- Reasons for one or two chatbots
    familiar = a[(a["second_chatbot"] == 0) & a["chatbot"].isin(["ChatGPT", "Gemini"])][
        "r1_familiar"
    ]
    rows.append(
        (
            "familiar_chatgpt_gemini_pct",
            100 * familiar.mean(),
            "ChatGPT and Gemini single-homers citing familiarity (%)",
        )
    )
    tasks = reasons.set_index("reason").loc["r2_tasks", DEV_MAIN]
    rows.append(
        (
            "tasks_min_pct",
            100 * tasks.min(),
            "two-chatbot users citing different chatbots for different tasks: lowest of the three (%)",
        )
    )
    rows.append(("tasks_max_pct", 100 * tasks.max(), "highest (%)"))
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
        description="Compare users by their most-used chatbot; write results/ under --out-dir."
    )
    p.add_argument(
        "--descriptive-sample",
        type=Path,
        default=PROCESSED / "core_sample.csv",
        help="sample of the descriptive statistics (default: %(default)s)",
    )
    p.add_argument(
        "--sample",
        type=Path,
        default=PROCESSED / "regression_sample.csv",
        help="sample of the models (default: %(default)s)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS,
        help="outputs folder; results/developers/ goes under it (default: %(default)s)",
    )
    return p.parse_args(argv)


def main(argv=None):
    """Compare the chatbots and write the results to results/developers/ under --out-dir.

    Args:
        argv: The command-line arguments (default: sys.argv).
    """
    args = parse_args(argv)
    results = args.out_dir / "results" / "developers"
    a = recode(
        pd.read_csv(
            args.descriptive_sample, low_memory=False, float_precision="round_trip"
        )
    )
    a = a.merge(code_themes(a), on="respondent_id")
    s = recode(pd.read_csv(args.sample, low_memory=False, float_precision="round_trip"))
    s = s.merge(code_themes(s), on="respondent_id")
    s = s.assign(cbi_z=standardize(s["cbi"]))

    domains = use_cases(a)
    correlations, coding, power = (
        use_case_correlations(domains),
        coding_outside_computer(a),
        chatbot_power(s),
    )
    usage_rows, usage_r2 = usage_models(s)
    breadth_usage = r_squared(s["n_domains"], s, USAGE)
    users_rows, odds_ratios = users_models(s)
    estimates_table = estimates(
        usage_rows + users_rows + use_cases_models(s) + benefits_models(s)
    )
    table = benefit_table(s, estimates_table)
    means = subgroup_means(a)
    profiles, reasons, themes, variance = (
        profile(a),
        homing_reasons(a),
        themes_by_chatbot(a),
        variance_decomposition(s),
    )
    tables = {
        "chatbot_sizes": chatbot_sizes(a),
        "chatbot_power": power,
        "profile_by_chatbot": profiles,
        "adoption_funnel": adoption_funnel(a),
        "multihoming_by_chatbot": multihoming(a),
        "use_cases_by_chatbot": domains,
        "use_cases_correlations": correlations,
        "effects_by_chatbot": effects(a),
        "homing_reasons": reasons,
        "themes_by_chatbot": themes,
        "coding_outside_computer": coding,
        "usage_r2": usage_r2,
        "users_odds_ratios": odds_ratios,
        "estimates": estimates_table,
        "benefits_successive_controls": successive_controls(s),
        "benefits_regression": table,
        "benefits_shapley_r2": variance,
        "benefits_subgroup_means": means,
        "benefits_subgroup_ranges": subgroup_ranges(means),
    }
    results.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(results / f"{name}.csv", index=False)
    numbers = quoted_numbers(
        a,
        s,
        estimates_table,
        profiles,
        reasons,
        themes,
        usage_r2,
        breadth_usage,
        variance,
        correlations,
    )
    numbers.to_csv(results / "numbers_compare_chatbots.csv", index=False)

    print(f"Comparing chatbots: core sample {len(a)}, regression sample {len(s)}")
    print("\n=== Numbers quoted in the text ===")
    print(numbers.to_string(index=False, float_format="{:.6g}".format))
    print(f"\nDone. Tables are in {results}")


if __name__ == "__main__":
    main()
