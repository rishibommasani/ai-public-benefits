"""Macros for the numbers the text quotes on the sample's composition and chatbot use.

Reads outputs/results/census_comparison/:
    run_marginals.py        marginals
    run_text_statistics.py  numbers_text_statistics
The core sample's size is a samples macro (\\SampleCoreN).
"""

from aibenefits.report.utils import io, latex

SECTION = "census_comparison"


def composition():
    """The sample against the Census, and education."""
    marginals = io.load(SECTION, "marginals")
    numbers = io.numbers(SECTION, "text_statistics")
    return "Composition (descriptives text; core sample)", [
        (
            "CensusAgeFiftyFiveSixtyFourSurvey",
            latex.text_number(
                io.cell(marginals, "survey_pct", block="Age", category="55–64"), 1
            ),
            "aged 55-64, our sample (%): the text's 'overrepresents people ages 55-64'",
        ),
        (
            "CensusAgeFiftyFiveSixtyFourUS",
            latex.text_number(
                io.cell(marginals, "us_pct", block="Age", category="55–64"), 1
            ),
            "aged 55-64, US adults, ACS 2024 (%)",
        ),
        (
            "CensusBachelorTwentyFivePlus",
            latex.text_number(numbers["ba_plus_25_plus_pct"], 0),
            "bachelor's degree or higher, respondents aged 25+ (%)",
        ),
    ]


def chatbot_use():
    """Experience, frequency, most-used chatbot, multi-homing, paying and work use."""
    numbers = io.numbers(SECTION, "text_statistics")
    return "Chatbot use (descriptives text; core sample, shares of all respondents)", [
        (
            "CensusTenureOverYear",
            latex.text_number(numbers["tenure_over_year_pct"], 0),
            "used chatbots for more than a year (%): the text's 'over two-thirds'",
        ),
        (
            "CensusDaily",
            latex.text_number(numbers["daily_pct"], 0),
            "use chatbots at least daily (%)",
        ),
        (
            "CensusMostUsedChatgpt",
            latex.text_number(numbers["most_used_chatgpt_pct"], 0),
            "most-used chatbot: ChatGPT (%)",
        ),
        (
            "CensusMostUsedGemini",
            latex.text_number(numbers["most_used_gemini_pct"], 0),
            "most-used chatbot: Gemini (%)",
        ),
        (
            "CensusMostUsedClaude",
            latex.text_number(numbers["most_used_claude_pct"], 0),
            "most-used chatbot: Claude (%)",
        ),
        (
            "CensusSecondChatbot",
            latex.text_number(numbers["second_chatbot_pct"], 0),
            "regularly use a second chatbot (%): the text's 'a majority'",
        ),
        (
            "CensusPaysPersonally",
            latex.text_number(numbers["pays_personally_pct"], 0),
            "personally pay for the most-used chatbot (%)",
        ),
        (
            "CensusOutsideWork",
            latex.text_number(numbers["outside_work_pct"], 0),
            "use the most-used chatbot outside work (%): the text's 'nearly all'",
        ),
        (
            "CensusWorkUse",
            latex.text_number(numbers["work_use_pct"], 0),
            "use the most-used chatbot for work at least occasionally (%)",
        ),
    ]


BLOCKS = [composition, chatbot_use]


def main():
    """Write outputs/latex_macros/census_comparison/numbers.tex."""
    io.build_macros(BLOCKS, SECTION)


if __name__ == "__main__":
    main()
