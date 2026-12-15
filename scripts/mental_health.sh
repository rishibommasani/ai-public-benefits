#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Mental health: results -> outputs/results/mental_health/, figures -> outputs/figures/,
# tables -> outputs/latex_tables/mental_health/, macros -> outputs/latex_macros/mental_health/
scripts/ensure_samples.sh
uv run python -m aibenefits.analysis.mental_health.run_mental_health
uv run python -m aibenefits.report.figures.mental_health
uv run python -m aibenefits.report.latex_tables.mental_health
uv run python -m aibenefits.report.latex_macros.mental_health
