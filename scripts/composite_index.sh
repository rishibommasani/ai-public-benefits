#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# The Consumer AI Benefits Index: results -> outputs/results/composite_index/,
# tables -> outputs/latex_tables/composite_index/, figures -> outputs/figures/,
# macros -> outputs/latex_macros/composite_index/
# The GDP-B comparison needs two private files that are not included: the GDP-B November 2026
# export and the respondent_id -> PROLIFIC_PID crosswalk of the public file. Pass them with
#   GDPB_FILE=/path/to/gdpb_export.xlsx CROSSWALK_FILE=/path/to/crosswalk.csv scripts/composite_index.sh
# Without them the comparison is skipped, and so are its tables and macros.
scripts/ensure_samples.sh
uv run python -m aibenefits.analysis.composite_index.run_cbi
uv run python -m aibenefits.analysis.composite_index.run_index_weights
if [[ -n "${GDPB_FILE:-}" && -n "${CROSSWALK_FILE:-}" ]]; then
  uv run python -m aibenefits.analysis.composite_index.run_gdpb_validation --gdpb "$GDPB_FILE" --crosswalk "$CROSSWALK_FILE"
else
  echo "Skipping run_gdpb_validation: set GDPB_FILE to the GDP-B export and CROSSWALK_FILE to the crosswalk (private, not included)."
fi
uv run python -m aibenefits.report.figures.composite_index
uv run python -m aibenefits.report.latex_tables.composite_index
uv run python -m aibenefits.report.latex_macros.composite_index
