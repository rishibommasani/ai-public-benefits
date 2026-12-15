#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Survey vs. Census marginals: results -> outputs/results/census_comparison/,
# tables -> outputs/latex_tables/census_comparison/, macros -> outputs/latex_macros/census_comparison/
scripts/ensure_samples.sh
uv run python -m aibenefits.analysis.census_comparison.run_marginals
uv run python -m aibenefits.analysis.census_comparison.run_text_statistics
uv run python -m aibenefits.report.latex_tables.census_comparison
uv run python -m aibenefits.report.latex_macros.census_comparison
