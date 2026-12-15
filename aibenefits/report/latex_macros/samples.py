"""Macros for the numbers the text quotes on the samples: filtration and sample sizes.

Reads data/processed/nov_2026/ (aibenefits/sample/build_samples.py): sample_flow.csv and
numbers_build_samples.csv.
"""

from aibenefits.report.utils import io, latex

SECTION = "samples"
# Steps of each flow, as parts of macro names: (step in sample_flow.csv, name)
CORE_STEPS = [
    ("Qualtrics reCAPTCHA score below 0.5", "Recaptcha"),
    ("Completed in under four minutes", "UnderFourMinutes"),
    ("Failed attention check 1 (instructed response)", "AttentionOne"),
    ("Failed attention check 2 (visual)", "AttentionTwo"),
    ("Neither a current nor a lapsed chatbot user", "NotUser"),
]
REGRESSION_STEPS = [
    ("ticked 'None of these' with another effect", "NoneWithEffect"),
    (
        "ticked 'did not do this before' with another substitute",
        "NotBeforeWithSubstitute",
    ),
    ("left the effects questions blank", "EffectsBlank"),
    ("uses no personal-use domain", "NoCategory"),
    ("left a usefulness rating blank", "UsefulnessBlank"),
    ("left a substitution question blank", "SubstitutionBlank"),
    ("missing a covariate", "MissingCovariate"),
]


def flow_rows(flow, sample, steps, prefix):
    """The dropped and remaining counts of each step of one sample's flow.

    Args:
        flow: sample_flow.csv.
        sample: The flow's sample column value.
        steps: (step, name) pairs.
        prefix: The start of each macro name.

    Returns:
        Two macro rows per step: {prefix}{name}Removed and {prefix}{name}Remaining.
    """
    rows = []
    for step, name in steps:
        rows += [
            (
                f"{prefix}{name}Removed",
                latex.text_count(io.cell(flow, "dropped", sample=sample, step=step)),
                f"{sample} flow: {step}, removed",
            ),
            (
                f"{prefix}{name}Remaining",
                latex.text_count(io.cell(flow, "remaining", sample=sample, step=step)),
                "remaining",
            ),
        ]
    return rows


def filtration():
    """The public file to the core sample."""
    flow = io.load_processed("sample_flow")
    numbers = io.as_numbers(io.load_processed("numbers_build_samples"))
    return "Filtration (public file to the core sample)", [
        (
            "SampleResponsesN",
            latex.text_count(
                io.cell(
                    flow,
                    "remaining",
                    sample="core",
                    step="Responses in the public file",
                )
            ),
            "responses in the public file",
        ),
        (
            "SampleQualityRemovedN",
            latex.text_count(numbers["quality_removed_n"]),
            "removed by the quality filters",
        ),
        *flow_rows(flow, "core", CORE_STEPS, "SampleCore"),
        (
            "SampleLapsedN",
            latex.text_count(
                io.cell(flow, "remaining_lapsed", sample="lapsed", step="start")
            ),
            "lapsed users who pass the quality filters",
        ),
        (
            "SampleCoreN",
            latex.text_count(
                io.cell(
                    flow,
                    "remaining",
                    sample="regression",
                    step="start (current users only)",
                )
            ),
            "core sample: current users who pass the quality filters",
        ),
        (
            "SampleCoreShareOfResponses",
            latex.text_number(numbers["core_share_of_responses_pct"], 1),
            "core sample as a share of the responses in the public file (%)",
        ),
    ]


def regression():
    """The core sample to the regression sample."""
    flow = io.load_processed("sample_flow")
    return "Regression sample", [
        *flow_rows(flow, "regression", REGRESSION_STEPS, "SampleRegression"),
        (
            "SampleRegressionN",
            latex.text_count(
                io.cell(
                    flow, "remaining", sample="regression", step="missing a covariate"
                )
            ),
            "regression sample",
        ),
    ]


def lapsed():
    """The two lapsed comparison samples."""
    flow = io.load_processed("sample_flow")
    last = "left a substitution question blank"
    return "Lapsed comparison samples", [
        (
            "SampleLapsedCoreN",
            latex.text_count(io.cell(flow, "remaining", sample="lapsed", step="start")),
            "lapsed core sample: core sample plus lapsed users",
        ),
        (
            "SampleLapsedRegressionN",
            latex.text_count(io.cell(flow, "remaining", sample="lapsed", step=last)),
            "lapsed regression sample",
        ),
        (
            "SampleLapsedRegressionCurrentN",
            latex.text_count(
                io.cell(flow, "remaining_current", sample="lapsed", step=last)
            ),
            "of whom current users",
        ),
        (
            "SampleLapsedRegressionLapsedN",
            latex.text_count(
                io.cell(flow, "remaining_lapsed", sample="lapsed", step=last)
            ),
            "of whom lapsed users",
        ),
    ]


BLOCKS = [filtration, regression, lapsed]


def main():
    """Write outputs/latex_macros/samples/numbers.tex."""
    io.build_macros(BLOCKS, SECTION)


if __name__ == "__main__":
    main()
