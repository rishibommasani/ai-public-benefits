#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Build every analytic sample in data/processed/nov_2026/ from the public survey file
# data/public/nov_2026/survey_responses_public.csv: samples -> data/processed/nov_2026/,
# macros -> outputs/latex_macros/samples/
# Options (passed to the sample builder only; the macros always read data/processed/nov_2026/):
# --input <file>, --out-dir <folder>
uv run python -m aibenefits.sample.build_samples "$@"
uv run python -m aibenefits.report.latex_macros.samples
