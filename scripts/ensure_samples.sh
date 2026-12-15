#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Build the analytic samples in data/processed/nov_2026/ if they are not there yet (called by
# each section script)
uv run python -c "import sys; from aibenefits.config import PROCESSED; sys.exit(not (PROCESSED / 'sample_flow.csv').exists())" || scripts/build_samples.sh
