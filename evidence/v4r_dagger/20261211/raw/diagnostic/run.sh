#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
SRC="$BASE/incoming/full_flight_dagger_400_source_20261210"
OPS="$BASE/deployment/full_flight_dagger_400_20261210"
D="$BASE/deployment/cert_diag_v12_20261211"
PY="$BASE/repo/.venv/bin/python"
cd "$SRC"
test "$(git rev-parse HEAD)" = "28b6f936a2d9f42debf56e15c57ea53a8ec78c5b"
test -z "$(git status --porcelain --untracked-files=no)"
test -f "$OPS/STOP"
test -f "$OPS/results/seed_17/generation_12.json"
export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
export PYTHONPATH="$SRC/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
"$PY" -B scripts/v4r_learned_drag.py evaluate --seeds 90022 90023 --development-reuse --model "mbrl_policy=$OPS/results/seed_17/policy_v12.json" --methods mbrl_policy --out "$D/replay" --workers 2 --evidence --certifier-q-margin 0.05
