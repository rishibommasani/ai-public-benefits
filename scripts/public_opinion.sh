#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Net-impact ratings: results -> outputs/results/public_opinion/, figures -> outputs/figures/,
# macros -> outputs/latex_macros/public_opinion/
scripts/ensure_samples.sh
uv run python -m aibenefits.analysis.public_opinion.run_overall_opinion
uv run python -m aibenefits.analysis.public_opinion.run_opinion_predictors
uv run python -m aibenefits.report.figures.public_opinion
uv run python -m aibenefits.report.latex_macros.public_opinion
