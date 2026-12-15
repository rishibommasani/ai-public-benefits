#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Build the samples, run every section (each draws its own figures, tables and macros), then
# draw the conceptual diagrams and the headline figure
scripts/build_samples.sh
for section in census_comparison adoption_benefits composite_index developers \
    mental_health public_opinion lapsed_users; do
    echo "=== $section"
    scripts/$section.sh
done
echo "=== conceptual figures"
uv run python -m aibenefits.report.figures.conceptual
echo "=== headline figure (reads the adoption_benefits and composite_index results)"
uv run python -m aibenefits.report.figures.headline
