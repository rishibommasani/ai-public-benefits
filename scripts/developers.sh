#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Comparing chatbots: results -> outputs/results/developers/, figures -> outputs/figures/,
# tables -> outputs/latex_tables/developers/, macros -> outputs/latex_macros/developers/
scripts/ensure_samples.sh
uv run python -m aibenefits.analysis.developers.run_compare_chatbots
uv run python -m aibenefits.report.figures.developers
uv run python -m aibenefits.report.latex_tables.developers
uv run python -m aibenefits.report.latex_macros.developers
