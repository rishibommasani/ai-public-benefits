#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Lapsed users: results -> outputs/results/lapsed_users/, figures -> outputs/figures/,
# tables -> outputs/latex_tables/lapsed_users/, macros -> outputs/latex_macros/lapsed_users/
scripts/ensure_samples.sh
uv run python -m aibenefits.analysis.lapsed_users.run_who_lapses
uv run python -m aibenefits.analysis.lapsed_users.run_benefits_harms
uv run python -m aibenefits.analysis.lapsed_users.run_breadth
uv run python -m aibenefits.analysis.lapsed_users.run_sentiment
uv run python -m aibenefits.analysis.lapsed_users.run_consistent_lapsed
uv run python -m aibenefits.analysis.lapsed_users.run_group_comparisons
uv run python -m aibenefits.report.figures.lapsed_users
uv run python -m aibenefits.report.latex_tables.lapsed_users
uv run python -m aibenefits.report.latex_macros.lapsed_users
