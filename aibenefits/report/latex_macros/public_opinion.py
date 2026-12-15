"""Macros for the numbers the text quotes on adopters' views of their chatbot use.

Reads outputs/results/public_opinion/:
    run_overall_opinion.py     overall_distributions, overall_agreement, overall_model and
                               numbers_overall_opinion
    run_opinion_predictors.py  predictors_sample, predictors_nested_fit, predictors_shapley,
                               predictors_coefficients, predictors_joint and
                               numbers_opinion_predictors
"""

from aibenefits.report.utils import io, latex

SECTION = "public_opinion"
# The two ratings, as parts of macro names: (rating in overall_distributions, name)
RATINGS = [("Current", "Current"), ("Three-year", "Future")]
# The five scores, as parts of macro names
SCORE_NAMES = {
    1: "StronglyNegative",
    2: "SomewhatNegative",
    3: "Neutral",
    4: "SomewhatPositive",
    5: "StronglyPositive",
}
# Usage-frequency levels, as parts of macro names, their numbers_overall_opinion names and labels
FREQUENCY_GROUPS = [
    ("WeeklyOrLess", "weekly_or_less", "about once a week or less"),
    ("FewTimesWeek", "few_times_week", "a few times a week"),
    ("OnceDay", "once_day", "about once a day"),
    ("MultipleDay", "multiple_day", "multiple times a day"),
]
# The three chatbots of the model sample, as parts of macro names: (name, predictors_sample column)
CHATBOTS = [
    ("ChatGPT", "n_chatgpt"),
    ("Gemini", "n_gemini"),
    ("Claude", "n_claude"),
]
# The Shapley-Owen blocks of M4 and the models that add them: (name, block, model)
BLOCKS_OF_R2 = [
    ("Demographics", "Demographics", "M1"),
    ("Usage", "Usage", "M2"),
    ("Chatbot", "Chatbot", "M3"),
    ("BenefitsIndex", "Benefits index", "M4"),
]


def coefficient_rows(table, model, term, name, description):
    """A coefficient and its 95% interval as two macros.

    Args:
        table: A coefficients CSV (model, term, estimate, ci_lo, ci_hi).
        model: The model.
        term: The term.
        name: The macro name, without the Coef or CI suffix.
        description: What the coefficient is.

    Returns:
        Two (macro name, value, description) rows.
    """
    row = io.row(table, model=model, term=term)
    return io.interval_rows(
        name,
        "Coef",
        row["estimate"],
        row["ci_lo"],
        row["ci_hi"],
        f"{description} (points on the 1-5 rating)",
    )


# ---------------------------------------------------------------- the views of adopters
def views():
    """The distribution and mean of each rating (core sample, the respondents who gave it)."""
    distributions = io.load(SECTION, "overall_distributions")
    numbers = io.numbers(SECTION, "overall_opinion")
    rows = []
    for rating, name in RATINGS:
        rows += [
            (
                f"Opinion{name}{SCORE_NAMES[score]}",
                latex.text_number(
                    io.cell(distributions, "pct", rating=rating, score=score), 0
                ),
                f"{rating.lower()} rating: {io.cell(distributions, 'label', rating=rating, score=score).lower()} (%)",
            )
            for score in SCORE_NAMES
        ]
        key = name.lower()
        rows += [
            (
                f"Opinion{name}Negative",
                latex.text_number(numbers[f"{key}_negative_pct"], 0),
                f"{rating.lower()} rating strongly or somewhat negative (%)",
            ),
            (
                f"Opinion{name}Positive",
                latex.text_number(numbers[f"{key}_positive_pct"], 0),
                f"{rating.lower()} rating somewhat or strongly positive (%)",
            ),
            (
                f"Opinion{name}Mean",
                latex.text_number(
                    io.cell(distributions, "mean", rating=rating, score=1), 1
                ),
                f"mean {rating.lower()} rating (1-5)",
            ),
        ]
    return "The views of adopters (core sample)", rows


def agreement():
    """How the two ratings agree, and the model of the three-year rating on the current one."""
    agree = io.load(SECTION, "overall_agreement")
    model = io.load(SECTION, "overall_model")
    return "Current and three-year ratings (core sample, both ratings given)", [
        (
            "OpinionRatingsN",
            latex.text_count(io.cell(agree, "n")),
            "respondents who gave both ratings",
        ),
        (
            "OpinionSameAnswer",
            latex.text_number(io.cell(agree, "pct_same"), 0),
            "same answer on both (%), 'about two-thirds'",
        ),
        (
            "OpinionFutureLessPositive",
            latex.text_number(io.cell(agree, "pct_future_more_negative"), 0),
            "three-year rating less positive than the current one (%)",
        ),
        (
            "OpinionFutureMorePositive",
            latex.text_number(io.cell(agree, "pct_future_more_positive"), 0),
            "three-year rating more positive than the current one (%)",
        ),
        (
            "OpinionFutureOnCurrentCoef",
            latex.text_number(io.cell(model, "estimate", term="current")),
            "OLS of the three-year rating on the current one",
        ),
        (
            "OpinionFutureOnCurrentCI",
            latex.text_interval(
                io.cell(model, "ci_lo", term="current"),
                io.cell(model, "ci_hi", term="current"),
            ),
            "95% CI",
        ),
        (
            "OpinionFutureOnCurrentP",
            latex.text_p(io.cell(model, "p", term="current")),
            "its p-value",
        ),
    ]


def frequency():
    """The share rating their current use positive, by usage frequency (core sample)."""
    numbers = io.numbers(SECTION, "overall_opinion")
    rows = []
    for name, key, label in FREQUENCY_GROUPS:
        rows += [
            (
                f"OpinionPositive{name}",
                latex.text_number(numbers[f"current_positive_{key}_pct"], 0),
                f"current rating somewhat or strongly positive, using chatbots {label} (%)",
            ),
            (
                f"OpinionPositive{name}N",
                latex.text_count(numbers[f"current_positive_{key}_n"]),
                "respondents",
            ),
        ]
    return "Positive current rating by usage frequency (core sample)", rows


# ---------------------------------------------------------------- predictors of views
def predictors_sample():
    """The three-chatbot model sample."""
    sample = io.load(SECTION, "predictors_sample")
    return "Predictors of views: the three-chatbot sample", [
        (
            "OpinionModelN",
            latex.text_count(io.cell(sample, "n_complete_cases")),
            "three-chatbot sample: regression sample, ChatGPT, Gemini or Claude, complete cases",
        ),
        *[
            (
                f"OpinionModel{name}N",
                latex.text_count(io.cell(sample, column)),
                f"of whom {name} users",
            )
            for name, column in CHATBOTS
        ],
    ]


def explained_variance():
    """R^2 of the full model, its Shapley-Owen shares and the nested path's gains."""
    fit = io.load(SECTION, "predictors_nested_fit")
    shapley = io.load(SECTION, "predictors_shapley")
    rows = [
        (
            "OpinionRsquared",
            latex.text_number(100 * io.cell(fit, "r2", model="M4"), 1),
            "R^2 of M4 (%)",
        )
    ]
    for name, block, model in BLOCKS_OF_R2:
        rows += [
            (
                f"OpinionShapley{name}",
                latex.text_number(100 * io.cell(shapley, "shapley", block=block), 1),
                f"Shapley-Owen share of M4's R^2: {block} (pp)",
            ),
            (
                f"OpinionSequential{name}",
                latex.text_number(100 * io.cell(fit, "delta_r2", model=model), 1),
                f"gain in R^2 when {model} adds it (pp)",
            ),
        ]
    return "Predictors of views: explained variance", rows


def coefficients():
    """The coefficients and joint tests the text quotes."""
    coefs = io.load(SECTION, "predictors_coefficients")
    joint = io.load(SECTION, "predictors_joint")
    numbers = io.numbers(SECTION, "opinion_predictors")
    return "Predictors of views: coefficients (M4 unless stated)", [
        *coefficient_rows(
            coefs, "M4", "cbi_z", "OpinionBenefitsIndex", "benefits index, per SD"
        ),
        *coefficient_rows(
            coefs,
            "M4",
            "party=Republican",
            "OpinionRepublican",
            "Republican vs Democrat",
        ),
        (
            "OpinionRepublicanMOneCoef",
            latex.text_number(
                io.cell(coefs, "estimate", model="M1", term="party=Republican")
            ),
            "Republican vs Democrat, M1",
        ),
        (
            "OpinionPartyQ",
            latex.text_p(
                io.cell(joint, "q", model="M4", test="Party identification"), "q"
            ),
            "party, joint Wald test: BH q-value",
        ),
        (
            "OpinionMenCoef",
            latex.text_number(
                io.cell(coefs, "estimate", model="M4", term="gender=Male")
            ),
            "men vs women (the gap the text quotes as women rating lower)",
        ),
        (
            "OpinionWomenCoef",
            latex.text_number(numbers["women_vs_men_coef"]),
            "women vs men",
        ),
        (
            "OpinionWomenCI",
            latex.text_interval(
                numbers["women_vs_men_ci_lo"], numbers["women_vs_men_ci_hi"]
            ),
            "95% CI",
        ),
        (
            "OpinionGenderQ",
            latex.text_p(io.cell(joint, "q", model="M4", test="Gender"), "q"),
            "gender, joint Wald test: BH q-value",
        ),
        (
            "OpinionChatbotQ",
            latex.text_p(
                io.cell(joint, "q", model="M4", test="Chatbot (vs ChatGPT)"), "q"
            ),
            "chatbot, joint Wald test: BH q-value",
        ),
    ]


BLOCKS = [
    views,
    agreement,
    frequency,
    predictors_sample,
    explained_variance,
    coefficients,
]


def main():
    """Write outputs/latex_macros/public_opinion/numbers.tex."""
    io.build_macros(BLOCKS, SECTION)


if __name__ == "__main__":
    main()
