"""Paths used across the project, all relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_VERSION = "nov_2026"  # the survey wave every analysis reads

DATA = ROOT / "data"
# The survey responses (committed)
PUBLIC = DATA / "public" / DEFAULT_VERSION / "survey_responses_public.csv"
PROCESSED_ROOT = DATA / "processed"  # samples built by aibenefits.sample.build_samples

PROCESSED = PROCESSED_ROOT / DEFAULT_VERSION

EXTERNAL = DATA / "external"  # third-party data: ACS tables

OUTPUTS = ROOT / "outputs"  # never committed; one folder per output type
RESULTS = OUTPUTS / "results"  # CSVs, .txt and .md outputs, one folder per section
LATEX_TABLES = OUTPUTS / "latex_tables"  # .tex tables, one folder per section
LATEX_MACROS = (
    OUTPUTS / "latex_macros"
)  # .tex macros for the numbers in the text, one folder per section
FIGURES = OUTPUTS / "figures"  # every figure, flat
