#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-runs/v4r_pcinit_probe_20261204}"
phase_pid=''
forward_stop() {
  if [[ -n "$phase_pid" ]]; then kill -TERM "$phase_pid" 2>/dev/null || true; fi
}
trap forward_stop TERM INT
"$PY" -m target_rl.v4r run --config configs/v4r_pcinit_no_lookahead.yaml \
  --out "$OUT" --cpu-budget "${CPU_BUDGET:-48}" --workers "${WORKERS:-48}" \
  --through benchmark --max-wall-hours 6 --resume &
phase_pid=$!
set +e
wait "$phase_pid"
phase_rc=$?
if kill -0 "$phase_pid" 2>/dev/null; then wait "$phase_pid"; phase_rc=$?; fi
set -e
if [[ "$phase_rc" -ne 0 ]]; then exit "$phase_rc"; fi
exec "$PY" -m target_rl.v4r.pcinit_probe --out "$OUT" --workers "${WORKERS:-48}"
