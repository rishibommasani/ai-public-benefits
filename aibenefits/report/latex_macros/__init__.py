"""LaTeX macros for the numbers quoted in the manuscript's text, one module per section.

Each module reads only saved outputs: cells of the results CSVs the section's run_* scripts
write to outputs/results/<section>/, and the rows of their numbers_<script>.csv (each run_*
script's quoted_numbers section, for numbers that are not a cell of a results CSV). It picks
values and formats them (a share as a percentage, rounding, the minus sign, the thousands
separator, intervals, p and q thresholds) and does no other arithmetic. Each module writes
outputs/latex_macros/<section>/numbers.tex; outputs/latex_macros/numbers.tex inputs them all.

    uv run python -m aibenefits.report.latex_macros             every section
    uv run python -m aibenefits.report.latex_macros.<section>   one section
"""

SECTIONS = [
    "samples",
    "adoption_benefits",
    "census_comparison",
    "composite_index",
    "developers",
    "mental_health",
    "lapsed_users",
    "public_opinion",
]
