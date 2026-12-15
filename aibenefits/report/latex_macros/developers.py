"""Macros for the numbers the text quotes on comparing chatbots: samples and power, adoption,
multi-homing, profiles, usage, adjusted contrasts and chatbot tests, user bases, household
activity categories and themes, effects, incorrect information (product or user), and the
reasons for one or two chatbots.

Reads outputs/results/developers/ (run_compare_chatbots.py): chatbot_sizes, chatbot_power,
adoption_funnel, multihoming_by_chatbot, profile_by_chatbot, usage_r2, users_odds_ratios,
use_cases_by_chatbot, themes_by_chatbot, coding_outside_computer, effects_by_chatbot,
homing_reasons, estimates, benefits_shapley_r2, and numbers_compare_chatbots.
"""

from aibenefits.analysis.developers.data import CHATBOT_KEY_BY_NAME, DEV_ALL, DEV_MAIN
from aibenefits.analysis.utils.recode import DOMAIN_LABELS
from aibenefits.report.utils import io, latex

SECTION = "developers"
# Adoption stages of the funnel: (column, part of the macro name)
FUNNEL_STAGES = [
    ("aware", "Aware"),
    ("tried", "Tried"),
    ("used_past_month", "PastMonth"),
    ("most_used", "MostUsed"),
    ("most_given_pastmo", "MostUsedOfPastMonth"),
]
# Profile rows quoted by chatbot: (measure, part of the macro name[, digits]); shares end in
# Share, means in Mean
QUOTED_PROFILE_SHARES = [
    ("Uses daily or more", "Daily"),
    ("3+ hours a week", "ThreeHours"),
    ("Uses it for work frequently", "WorkFrequent"),
    ("Pays personally", "PaysPersonally"),
    ("Age 55+", "AgeFiftyFivePlus"),
    ("Male", "Male"),
    ("Income $100k+", "IncomeHundredK"),
    ("Computer occupation", "ComputerOccupation"),
    ("Republican", "Republican"),
    ("Net positive for them today", "NetPositive"),
]
QUOTED_PROFILE_MEANS = [
    ("Personal-use domains (of 10)", "Categories", 1),
    ("Positive effects (of 8)", "PositiveEffects", 1),
    ("Benefits index (CBI)", "Index", 2),
]
# Chatbot contrasts quoted with their intervals: (estimates.csv outcome, part of the macro name)
QUOTED_CONTRASTS = [
    ("Uses chatbots daily or more", "Daily"),
    ("Uses chatbots 3+ hours a week", "ThreeHours"),
    ("Uses it frequently for work", "WorkFrequent"),
    ("Pays personally", "PaysPersonally"),
    ("Domain: emotional_health", "EmotionalHealth"),
    ("Domain: relationships", "Relationships"),
    ("Theme: Information lookup", "InfoLookup"),
    ("Theme: Personal advice", "PersonalAdvice"),
    ("Theme: Coding (work)", "Coding"),
    ("CBI (SD)", "Index"),
    ("Chatbot use currently net positive", "NetPositive"),
    ("Item: benefit_less_isolated", "LessIsolated"),
    ("Item: benefit_communicate", "Communicate"),
    ("Item: harm_incorrect_info", "IncorrectInfo"),
    ("Domain: shopping_travel", "Shopping"),
]
# Chatbot tests whose q-values are quoted, with and without the other-chatbot indicator: (outcome, name)
QUOTED_TESTS = [
    ("Regularly uses a second chatbot", "SecondChatbot"),
    ("Uses it frequently for work", "WorkFrequent"),
    ("Pays personally", "PaysPersonally"),
    ("Personal-use domains (count)", "Categories"),
    ("Theme: Personal advice", "PersonalAdvice"),
    ("Theme: Coding (work)", "Coding"),
    ("Item: benefit_less_isolated", "LessIsolated"),
    ("Item: benefit_communicate", "Communicate"),
    ("Item: harm_incorrect_info", "IncorrectInfo"),
    ("Domain: shopping_travel", "Shopping"),
    ("CBI (SD)", "Index"),
    ("Chatbot use currently net positive", "NetPositive"),
    ("Substitution: share replacing own effort", "OwnEffort"),
]
# Domains and themes quoted by chatbot: (key, part of the macro name)
QUOTED_DOMAINS = [
    ("emotional_health", "EmotionalHealth"),
    ("relationships", "Relationships"),
    ("shopping_travel", "Shopping"),
]
QUOTED_THEMES = [
    ("info_search", "InfoLookup"),
    ("personal_advice", "PersonalAdvice"),
    ("coding", "Coding"),
]
QUOTED_EFFECTS = [
    ("less_isolated", "LessIsolated"),
    ("communicate", "Communicate"),
    ("incorrect_info", "IncorrectInfo"),
]
# Multinomial odds ratios quoted with their intervals: (chatbot, term, part of the macro name)
QUOTED_USER_TERMS = [
    ("Gemini", "age=55+", "GeminiAgeFiftyFivePlus"),
    ("Claude", "computer_occ", "ClaudeComputerOccupation"),
]


def chatbot_part(chatbot):
    """A chatbot as part of a macro name: ChatGPT -> Chatgpt, Meta AI -> MetaAi, Other -> Other."""
    return latex.camel(CHATBOT_KEY_BY_NAME.get(chatbot, chatbot))


def pct(value, digits=0):
    """A 0-1 share as a percentage for a text macro."""
    return latex.text_number(100 * value, digits)


def contrast_rows(estimates, outcome, chatbot, name):
    """A chatbot contrast vs ChatGPT and its 95% interval as two macros.

    Args:
        estimates: estimates.csv.
        outcome: The model's outcome.
        chatbot: Gemini or Claude.
        name: The macro name, without the OR/Coef or CI suffix.

    Returns:
        Two (macro name, value, description) rows: an odds ratio (OR) for a logit, a coefficient
        (Coef) for OLS.
    """
    term = f"chatbot={chatbot}"
    row = io.row(estimates, outcome=outcome)
    suffix = "OR" if row["kind"] == "logit" else "Coef"
    return io.interval_rows(
        name,
        suffix,
        row[f"{term}_estimate"],
        row[f"{term}_ci_lo"],
        row[f"{term}_ci_hi"],
        f"{outcome}: {chatbot} vs ChatGPT",
    )


# ---------------------------------------------------------------- samples and adoption
def samples():
    """Users of each chatbot in the core and regression samples, and the power of the comparisons."""
    sizes = io.load(SECTION, "chatbot_sizes")
    power = io.load(SECTION, "chatbot_power")
    funnel = io.load(SECTION, "adoption_funnel")
    numbers = io.numbers(SECTION, "compare_chatbots")
    rows = []
    for chatbot in DEV_ALL:
        rows.append(
            (
                f"Chatbots{chatbot_part(chatbot)}N",
                latex.text_count(io.cell(sizes, "n", dev=chatbot)),
                f"core sample, most-used chatbot {chatbot}",
            )
        )
        if chatbot in funnel["dev"].values:
            rows.append(
                (
                    f"Chatbots{chatbot_part(chatbot)}MostUsedShare",
                    pct(io.cell(funnel, "most_used", dev=chatbot)),
                    "its share of the core sample (%)",
                )
            )
        rows.append(
            (
                f"Chatbots{chatbot_part(chatbot)}RegressionN",
                latex.text_count(io.cell(power, "n", dev=chatbot)),
                f"regression sample, most-used chatbot {chatbot}",
            )
        )
    rows += [
        (
            "ChatbotsAllOtherRegressionN",
            latex.text_count(
                sum(io.cell(power, "n", dev=c) for c in DEV_ALL if c not in DEV_MAIN)
            ),
            "regression sample, most-used chatbot Grok, Meta AI or Other (the other-chatbot indicator)",
        ),
        (
            "ChatbotsOtherCopilotN",
            latex.text_count(numbers["other_copilot_n"]),
            "core sample, most-used chatbot 'other' naming Microsoft Copilot",
        ),
        *[
            (
                f"ChatbotsMde{chatbot_part(chatbot)}",
                latex.text_number(io.cell(power, "mde_sd", dev=chatbot)),
                f"minimum detectable index difference from ChatGPT users, {chatbot} (80% power, SD)",
            )
            for chatbot in DEV_MAIN[1:]
        ],
    ]
    return "Samples and power", rows


def adoption():
    """The adoption funnel of the five named chatbots."""
    funnel = io.load(SECTION, "adoption_funnel")
    rows = [
        (
            f"Chatbots{chatbot_part(chatbot)}{stage}",
            pct(io.cell(funnel, column, dev=chatbot)),
            f"{chatbot}: {column} (%{', of its past-month users' if column == 'most_given_pastmo' else ''})",
        )
        for chatbot in funnel["dev"]
        for column, stage in FUNNEL_STAGES
    ]
    rows.append(
        (
            "ChatbotsMetaAiMostUsedPaysN",
            latex.text_count(io.cell(funnel, "n_most_used_and_pays", dev="Meta AI")),
            "Meta AI most used and paid for personally (the funnel's last stage)",
        )
    )
    n = funnel["n"].unique()
    assert len(n) == 1, f"the funnel's chatbots have different n: {n}"
    rows.append(
        (
            "ChatbotsFunnelN",
            latex.text_count(n[0]),
            "respondents in the adoption funnel (core sample, valid answers)",
        )
    )
    return "Adoption funnel (fig14_dev_adoption; core sample)", rows


def multihoming():
    """Two or more chatbots, a regular second chatbot, and the other chatbots used."""
    table = io.load(SECTION, "multihoming_by_chatbot")
    profile = io.load(SECTION, "profile_by_chatbot")
    rows = []
    for chatbot in DEV_MAIN + ["All"]:
        rows += [
            (
                f"ChatbotsTwoPlus{chatbot_part(chatbot)}",
                pct(io.cell(table, "two_plus_past_month", dev=chatbot)),
                f"{chatbot}: used two or more chatbots in the past month (%)",
            ),
            (
                f"ChatbotsRegularSecond{chatbot_part(chatbot)}",
                pct(io.cell(table, "regular_second", dev=chatbot)),
                f"{chatbot}: regularly uses a second chatbot (%)",
            ),
        ]
    rows += [
        (
            "ChatbotsRegularSecondQ",
            latex.text_p(
                io.cell(profile, "q", measure="Regularly uses a second chatbot"), "q"
            ),
            "regular second chatbot, test across the three chatbots: BH q-value",
        ),
        *[
            (
                f"Chatbots{chatbot_part(chatbot)}UsedChatgptOrGemini",
                pct(io.cell(table, "used_chatgpt_or_gemini", dev=chatbot)),
                f"{chatbot} users who used ChatGPT or Gemini in the past month (%)",
            )
            for chatbot in ("Claude",)
        ],
        (
            "ChatbotsClaudeSecondUsedChatgptOrGemini",
            pct(
                io.cell(table, "used_chatgpt_or_gemini_if_regular_second", dev="Claude")
            ),
            "the same, Claude users with a regular second chatbot (%)",
        ),
        (
            "ChatbotsChatgptUsedGemini",
            pct(io.cell(table, "used_gemini", dev="ChatGPT")),
            "ChatGPT users who used Gemini in the past month (%)",
        ),
        (
            "ChatbotsGeminiUsedChatgpt",
            pct(io.cell(table, "used_chatgpt", dev="Gemini")),
            "Gemini users who used ChatGPT in the past month (%)",
        ),
    ]
    return "Multi-homing (core sample)", rows


# ---------------------------------------------------------------- profiles and models
def profiles():
    """Usage, demographic and benefit shares and means by chatbot (core sample)."""
    table = io.load(SECTION, "profile_by_chatbot")
    rows = []
    for measure, name in QUOTED_PROFILE_SHARES:
        rows += [
            (
                f"Chatbots{chatbot_part(chatbot)}{name}Share",
                pct(io.cell(table, chatbot, measure=measure)),
                f"{chatbot}: {measure} (%)",
            )
            for chatbot in DEV_MAIN
        ]
    for measure, name, digits in QUOTED_PROFILE_MEANS:
        rows += [
            (
                f"Chatbots{chatbot_part(chatbot)}{name}Mean",
                latex.text_number(io.cell(table, chatbot, measure=measure), digits),
                f"{chatbot}: {measure}, mean",
            )
            for chatbot in DEV_MAIN
        ]
    return "Profiles by chatbot (profile_by_chatbot; core sample)", rows


def usage_variance():
    """How much of the variance in usage the most-used chatbot explains."""
    numbers = io.numbers(SECTION, "compare_chatbots")
    breadth = io.row(io.load(SECTION, "usage_r2"), variable="n_domains")
    return "Variance in usage explained (regression sample)", [
        (
            "ChatbotsUsageRsquaredChatbotMax",
            pct(numbers["usage_r2_chatbot_max"], 1),
            "R^2 of a usage measure (not payment) on the most-used chatbot alone: highest (%)",
        ),
        (
            "ChatbotsUsageRsquaredNoClaudeMax",
            pct(numbers["usage_r2_chatbot_no_claude_max"], 1),
            "the same without Claude users (%)",
        ),
        (
            "ChatbotsUsageRsquaredDemographicsMin",
            pct(numbers["usage_r2_demographics_min"], 1),
            "R^2 on demographics alone: lowest (%)",
        ),
        (
            "ChatbotsUsageRsquaredDemographicsMax",
            pct(numbers["usage_r2_demographics_max"], 1),
            "highest (%)",
        ),
        *[
            (
                f"ChatbotsBreadthRsquared{latex.camel(block)}",
                pct(value, 1),
                f"R^2 of the number of household activity categories on {block} alone (%)",
            )
            for block, value in [
                ("chatbot", breadth["r2_dev"]),
                ("demographics", breadth["r2_demo"]),
                ("usage", numbers["breadth_r2_usage"]),
            ]
        ],
    ]


def contrasts():
    """Adjusted contrasts with ChatGPT users and the q-values of the chatbot tests."""
    estimates = io.load(SECTION, "estimates")
    rows = []
    for outcome, name in QUOTED_CONTRASTS:
        for chatbot in ("Gemini", "Claude"):
            rows += contrast_rows(
                estimates, outcome, chatbot, f"Chatbots{chatbot_part(chatbot)}{name}"
            )
    for outcome, name in QUOTED_TESTS:
        rows += [
            (
                f"Chatbots{name}Q",
                latex.text_p(io.cell(estimates, "focal_q", outcome=outcome), "q"),
                f"{outcome}: chatbot test (Gemini and Claude vs ChatGPT), BH q-value",
            ),
            (
                f"Chatbots{name}AllQ",
                latex.text_p(io.cell(estimates, "all_q", outcome=outcome), "q"),
                "with other chatbots (incl. Grok, Meta AI) added",
            ),
        ]
    return (
        "Adjusted contrasts with ChatGPT users and chatbot tests (estimates; regression sample)",
        rows,
    )


def user_base():
    """Who uses each chatbot: the multinomial logit."""
    odds = io.load(SECTION, "users_odds_ratios")
    numbers = io.numbers(SECTION, "compare_chatbots")
    rows = [
        (
            "ChatbotsUsersAssociatedN",
            latex.text_count(numbers["users_associated_n"]),
            "characteristics associated with the most-used chatbot (q < 0.05)",
        ),
        (
            "ChatbotsUsersAssociatedQMax",
            latex.text_number(numbers["users_associated_q_max"], 3),
            "their highest q",
        ),
        (
            "ChatbotsUsersNotAssociatedN",
            latex.text_count(numbers["users_not_associated_n"]),
            "characteristics not associated with the most-used chatbot (q >= 0.05)",
        ),
        (
            "ChatbotsUsersNotAssociatedQMin",
            latex.text_number(numbers["users_not_associated_q_min"], 3),
            "their lowest q",
        ),
    ]
    for chatbot, term, name in QUOTED_USER_TERMS:
        row = io.row(odds, dev=chatbot, term=term)
        rows += io.interval_rows(
            f"Chatbots{name}",
            "OR",
            row["estimate"],
            row["ci_lo"],
            row["ci_hi"],
            f"multinomial logit: {chatbot} vs ChatGPT, {term}, odds ratio",
        )
    return "User base (multinomial logit; regression sample)", rows


# ---------------------------------------------------------------- activities
def activities():
    """Household activity categories and open-ended themes by chatbot."""
    domains = io.load(SECTION, "use_cases_by_chatbot")
    themes = io.load(SECTION, "themes_by_chatbot")
    coding = io.load(SECTION, "coding_outside_computer")
    numbers = io.numbers(SECTION, "compare_chatbots")
    rows = [
        (
            "ChatbotsDomainCorrMin",
            latex.text_number(numbers["domain_share_corr_min"]),
            "correlation of the category shares between two chatbots: lowest",
        ),
        (
            "ChatbotsDomainCorrMax",
            latex.text_number(numbers["domain_share_corr_max"]),
            "highest",
        ),
        (
            "ChatbotsDomainsDifferN",
            latex.text_count(numbers["domains_differ_n"]),
            "categories whose chatbot test has q < 0.05",
        ),
        (
            "ChatbotsDomainsDifferAllN",
            latex.text_count(numbers["domains_differ_all_n"]),
            "of which also with other chatbots added",
        ),
    ]
    for key, name in QUOTED_DOMAINS:
        rows += [
            (
                f"Chatbots{chatbot_part(chatbot)}{name}Share",
                pct(io.cell(domains, f"share_{chatbot}", domain=DOMAIN_LABELS[key])),
                f"{chatbot}: uses it for {DOMAIN_LABELS[key]} (%)",
            )
            for chatbot in DEV_MAIN
        ]
    for theme, name in QUOTED_THEMES:
        rows += [
            (
                f"Chatbots{chatbot_part(chatbot)}{name}ThemeShare",
                pct(io.cell(themes, "share", theme=theme, dev=chatbot)),
                f"{chatbot}: theme {theme}, share of substantive answers (%)",
            )
            for chatbot in DEV_MAIN
        ]
    rows += [
        (
            "ChatbotsInfoLookupMin",
            latex.text_number(numbers["info_lookup_min_pct"], 0),
            "information lookup theme: lowest of the three chatbots (%)",
        ),
        (
            "ChatbotsInfoLookupMax",
            latex.text_number(numbers["info_lookup_max_pct"], 0),
            "highest (%)",
        ),
        *[
            (
                f"Chatbots{chatbot_part(chatbot)}CodingOutsideComputer",
                pct(io.cell(coding, "share", dev=chatbot)),
                f"coding theme at work outside computer occupations, {chatbot} users (%)",
            )
            for chatbot in coding["dev"]
        ],
    ]
    return "Household activity categories and themes (core sample)", rows


# ---------------------------------------------------------------- effects
def effects():
    """Positive and negative effects by chatbot, and the variance in benefits explained."""
    table = io.load(SECTION, "effects_by_chatbot")
    variance = io.load(SECTION, "benefits_shapley_r2")
    numbers = io.numbers(SECTION, "compare_chatbots")
    rows = []
    for item, name in QUOTED_EFFECTS:
        rows += [
            (
                f"Chatbots{chatbot_part(chatbot)}{name}Share",
                pct(io.cell(table, chatbot, item=item)),
                f"{chatbot}: {item} (%)",
            )
            for chatbot in DEV_MAIN
        ]
    rows += [
        (
            "ChatbotsPositiveEffectsMin",
            latex.text_number(numbers["positive_effects_mean_min"], 1),
            "mean positive effects (of 8): lowest of the three chatbots",
        ),
        (
            "ChatbotsPositiveEffectsMax",
            latex.text_number(numbers["positive_effects_mean_max"], 1),
            "highest",
        ),
        (
            "ChatbotsNetPositiveMin",
            latex.text_number(numbers["net_positive_min_pct"], 0),
            "currently net positive: lowest of the three chatbots (%)",
        ),
        (
            "ChatbotsNetPositiveMax",
            latex.text_number(numbers["net_positive_max_pct"], 0),
            "highest (%)",
        ),
        (
            "ChatbotsIndexMeanMin",
            latex.text_number(numbers["cbi_mean_min"]),
            "mean benefits index: lowest of the three",
        ),
        ("ChatbotsIndexMeanMax", latex.text_number(numbers["cbi_mean_max"]), "highest"),
        (
            "ChatbotsShapleyIndexChatbot",
            pct(
                io.cell(variance, "shapley", outcome="Benefits index", block="Chatbot"),
                1,
            ),
            "Shapley-Owen share of the benefits index's R^2 of the most-used chatbot (pp)",
        ),
    ]
    for block in ("chatbot", "demographics", "usage", "use_cases"):
        rows += [
            (
                f"ChatbotsShapley{latex.camel(block)}Min",
                latex.text_number(numbers[f"shapley_{block}_min_pp"], 1),
                f"Shapley-Owen share of R^2 of {block}, over the benefit outcomes: lowest (pp)",
            ),
            (
                f"ChatbotsShapley{latex.camel(block)}Max",
                latex.text_number(numbers[f"shapley_{block}_max_pp"], 1),
                "highest (pp)",
            ),
        ]
    rows += [
        (
            "ChatbotsIndexGapMin",
            latex.text_number(numbers["cbi_gap_min_sd"]),
            "adjusted index difference from ChatGPT users: lowest (SD)",
        ),
        (
            "ChatbotsIndexGapMax",
            latex.text_number(numbers["cbi_gap_max_sd"]),
            "highest (SD)",
        ),
        (
            "ChatbotsSubstitutionQMin",
            latex.text_number(numbers["substitution_q_min"], 3),
            "chatbot tests of the substitution measures: lowest q",
        ),
        (
            "ChatbotsOtherBenefitQMin",
            latex.text_number(numbers["other_benefit_tests_q_min"], 3),
            "chatbot tests of the index and net positive sentiment: lowest q",
        ),
        (
            "ChatbotsDisagreeingTestsN",
            latex.text_count(numbers["disagreeing_tests_n"]),
            "chatbot tests whose conclusion changes at q < 0.05 when other chatbots are added",
        ),
        (
            "ChatbotsTestsN",
            latex.text_count(numbers["chatbot_tests_n"]),
            "chatbot tests with both versions",
        ),
    ]
    return (
        "Effects by chatbot (core sample; variance and tests: regression sample)",
        rows,
    )


def incorrect_information():
    """Incorrect information: the product or who adopts it."""
    estimates = io.load(SECTION, "estimates")
    tried = "Product vs user: tried Claude (non-Claude users)"
    primary = "Product vs user: Claude vs other past-month Claude users"
    rows = []
    for outcome, name, shares in [
        (tried, "TriedClaude", [("share_tried", "Tried"), ("share_not", "NotTried")]),
        (
            primary,
            "ClaudePrimary",
            [("share_claude", "Claude"), ("share_other", "Other")],
        ),
    ]:
        rows += [
            (
                f"Chatbots{name}OR",
                latex.text_number(io.cell(estimates, "estimate", outcome=outcome)),
                f"{outcome}: odds ratio",
            ),
            (
                f"Chatbots{name}CI",
                latex.text_interval(
                    io.cell(estimates, "ci_lo", outcome=outcome),
                    io.cell(estimates, "ci_hi", outcome=outcome),
                ),
                "95% CI",
            ),
        ]
        rows += [
            (
                f"Chatbots{name}{part}Share",
                pct(io.cell(estimates, column, outcome=outcome)),
                f"reporting incorrect information: {column} (%, regression sample)",
            )
            for column, part in shares
        ]
    return "Incorrect information: product or user (regression sample)", rows


# ---------------------------------------------------------------- reasons
def reasons():
    """Reasons for using one chatbot or two."""
    table = io.load(SECTION, "homing_reasons")
    numbers = io.numbers(SECTION, "compare_chatbots")
    rows = [
        (
            "ChatbotsFamiliarChatgptGemini",
            latex.text_number(numbers["familiar_chatgpt_gemini_pct"], 0),
            "ChatGPT and Gemini single-homers citing familiarity (%)",
        ),
        (
            "ChatbotsClaudeFamiliar",
            pct(io.cell(table, "Claude", reason="r1_familiar")),
            "Claude single-homers citing familiarity (%)",
        ),
        (
            "ChatbotsFamiliarQ",
            latex.text_p(io.cell(table, "q", reason="r1_familiar"), "q"),
            "familiarity, test across the three chatbots: BH q-value",
        ),
        *[
            (
                f"Chatbots{chatbot_part(chatbot)}Accurate",
                pct(io.cell(table, chatbot, reason="r1_accurate")),
                f"{chatbot} single-homers citing accuracy (%)",
            )
            for chatbot in ("Claude", "ChatGPT", "Gemini")
        ],
        (
            "ChatbotsAccurateQ",
            latex.text_p(io.cell(table, "q", reason="r1_accurate"), "q"),
            "accuracy, test across the three chatbots: BH q-value",
        ),
        (
            "ChatbotsClaudeSingleN",
            latex.text_count(io.cell(table, "n_Claude", reason="r1_familiar")),
            "Claude single-homers",
        ),
        (
            "ChatbotsTasksMin",
            latex.text_number(numbers["tasks_min_pct"], 0),
            "two-chatbot users citing different chatbots for different tasks: lowest of the three (%)",
        ),
        (
            "ChatbotsTasksMax",
            latex.text_number(numbers["tasks_max_pct"], 0),
            "highest (%)",
        ),
    ]
    return "Reasons for one or two chatbots (fig33_dev_homing; core sample)", rows


BLOCKS = [
    samples,
    adoption,
    multihoming,
    profiles,
    usage_variance,
    contrasts,
    user_base,
    activities,
    effects,
    incorrect_information,
    reasons,
]


def main():
    """Write outputs/latex_macros/developers/numbers.tex."""
    io.build_macros(BLOCKS, SECTION)


if __name__ == "__main__":
    main()
