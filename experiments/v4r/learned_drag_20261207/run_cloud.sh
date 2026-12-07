#!/usr/bin/env bash
# One preregistered paired evaluation; see PROTOCOL.md. Never rerun into an existing output directory.
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/learned_drag_independent_20261207"
SRC="$BASE/incoming/source_learned_drag_20261207"
HERE=experiments/v4r/learned_drag_20261207
cd "$SRC"
(set -o noclobber; date -Is > "$OPS/started")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$SRC/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
git diff --exit-code
test "$(git rev-parse HEAD)" = "$(cat "$OPS/expected_commit")"
(cd "$HERE" && sha256sum -c MODEL.sha256)
printf '%s\n' "$$" > "$OPS/driver.pid"
exec "$BASE/repo/.venv/bin/python" -B scripts/v4r_learned_drag.py evaluate \
    --seeds 71000 71255 --model "$HERE/drag_model.json" --certifier-q-margin 0.05 \
    --out "$OPS/evaluation" --workers 48 --evidence > "$OPS/run.log" 2>&1
