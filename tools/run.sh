#!/usr/bin/env bash
# Execute notebooks in place (outputs saved). Usage: bash tools/run.sh notebooks/01_*.ipynb
set -euo pipefail
for nb in "$@"; do
  echo "== $nb"
  IE582_HEADLESS=1 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=${CELL_TIMEOUT:-1200} "$nb" 2>&1 | grep -v -E "frozen modules|PYDEVD|^0.00s" || true
done
