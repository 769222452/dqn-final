#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
PKG="$BASE/incoming/conference_300s_2091_v2_20261203"
SRC="$PKG/source"
PY="$BASE/repo/.venv/bin/python"
FORMAL="$OPS/formal"
test -f "$OPS/formal_prepared_at.txt"
test -d "$SRC" && test -x "$PY"
test ! -e "$FORMAL/attempt-${SLURM_JOB_ID}"
"$PY" -B "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
    --archive "$PKG/conference_source.tar.gz" --plan "$PKG/conference_pilot_plan.json" \
    --source "$SRC" > "$FORMAL/source_verification-${SLURM_JOB_ID}.json"
"$PY" -B "$OPS/verify_formal.py" --formal-manifest "$PKG/formal_manifest.json" \
    --source-manifest "$PKG/source_manifest.json" --full-plan "$PKG/conference_full_plan.json" \
    > "$FORMAL/plan_verification-${SLURM_JOB_ID}.json"
"$PY" -B "$SRC/experiments/conference_evidence/prepare_runtime.py" \
    > "$FORMAL/asset_verification-${SLURM_JOB_ID}.json"
export CONFERENCE_SOURCE_COMMIT
CONFERENCE_SOURCE_COMMIT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_commit"])' \
    "$PKG/formal_manifest.json")
export PYTHONPATH="$SRC/src" PYTHONUNBUFFERED=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_CONFIG TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
"$PY" - <<'PY'
import os
cpus=len(os.sched_getaffinity(0))
assert cpus>=32, f"Expected 32 allocated CPUs, found {cpus}"
assert len(os.environ['CONFERENCE_SOURCE_COMMIT'])==40
print(f'ALLOCATION_CPUS={cpus}',flush=True)
PY
date -Is > "$FORMAL/started-${SLURM_JOB_ID}.txt"
"$PY" -B "$OPS/formal_driver.py" --python "$PY" --source "$SRC" \
    --source-manifest "$PKG/source_manifest.json" --plan "$PKG/conference_full_plan.json" \
    --root "$FORMAL" --attempt "$FORMAL/attempt-${SLURM_JOB_ID}" \
    --workers 30 --case-timeout-s 19800 --launch-until-s 64800 \
    > "$FORMAL/driver-${SLURM_JOB_ID}.log" 2>&1
date -Is > "$FORMAL/finished-${SLURM_JOB_ID}.txt"
printf 'FORMAL_ATTEMPT=%s\n' "$SLURM_JOB_ID"
