#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Redraw every figure and rewrite every table and macro from the existing results (run the
# section scripts first): figures -> outputs/figures/, tables -> outputs/latex_tables/,
# macros -> outputs/latex_macros/
for script in conceptual adoption_benefits composite_index developers mental_health \
    lapsed_users public_opinion headline; do
    uv run python -m aibenefits.report.figures.$script
done
for script in census_comparison composite_index developers mental_health lapsed_users; do
    uv run python -m aibenefits.report.latex_tables.$script
done
uv run python -m aibenefits.report.latex_macros
