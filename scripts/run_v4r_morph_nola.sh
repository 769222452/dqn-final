#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-runs/v4r_morph_nola_20261203}"
CPU_BUDGET="${CPU_BUDGET:-${SLURM_CPUS_PER_TASK:-48}}"
WORKERS="${WORKERS:-48}"
THROUGH="${THROUGH:-report}"
# No old pilot/full wrapper and no automatic retry or expansion.
exec "$PY" -m target_rl.v4r run --config configs/v4r_morph_no_lookahead.yaml \
  --out "$OUT" --cpu-budget "$CPU_BUDGET" --workers "$WORKERS" --through "$THROUGH" \
  --max-wall-hours 24 --resume
