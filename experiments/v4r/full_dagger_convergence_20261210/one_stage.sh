#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/full_flight_dagger_400_20261210"
SRC="$BASE/incoming/full_flight_dagger_400_source_20261210"
HERE=experiments/v4r/full_dagger_convergence_20261210
PY="$BASE/repo/.venv/bin/python"
cd "$SRC"
test "$(git rev-parse HEAD)" = "$(cat "$OPS/expected_commit")"
test -z "$(git status --porcelain --untracked-files=no)"
export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
export PYTHONPATH="$SRC/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
if [[ ! -f "$OPS/tests_passed.txt" ]]; then
  "$PY" -B -m pytest -q tests/test_v4r_full_dagger_convergence.py \
    tests/test_v4r_full_dagger_groups.py tests/test_v4r_full_dagger_overlap.py \
    tests/test_v4r_policy_control.py \
    tests/test_v4r_learned_drag_driver.py tests/test_v4r_learned_drag.py tests/test_plan_identity.py
  date -Is > "$OPS/tests_passed.txt"
fi
"$PY" -B "$HERE/driver.py" --step --out "$OPS/results"
