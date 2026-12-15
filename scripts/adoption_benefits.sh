#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Household adoption and positive effects: results -> outputs/results/adoption_benefits/,
# figures -> outputs/figures/, macros -> outputs/latex_macros/adoption_benefits/
scripts/ensure_samples.sh
uv run python -m aibenefits.analysis.adoption_benefits.run_activity_use
uv run python -m aibenefits.analysis.adoption_benefits.run_effects
uv run python -m aibenefits.report.figures.adoption_benefits
uv run python -m aibenefits.report.latex_macros.adoption_benefits
