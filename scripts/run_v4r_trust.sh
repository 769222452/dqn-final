#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
PY="${PY:-.venv/bin/python}"
exec "$PY" -m target_rl.v4r run --config configs/v4r_trust_no_lookahead.yaml \
  --out "${OUT:-runs/v4r_trust_20261203}" --cpu-budget "${CPU_BUDGET:-48}" \
  --workers "${WORKERS:-48}" --through "${THROUGH:-report}" --max-wall-hours 24 --resume
