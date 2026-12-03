#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
PKG="$BASE/incoming/conference_300s_2091_v2_20261203"
SRC="$PKG/source"
PY="$BASE/repo/.venv/bin/python"
ATTEMPT="$OPS/pilot-job-${SLURM_JOB_ID}"
test -f "$OPS/prepared_at.txt"
test -d "$SRC" && test -x "$PY"
test ! -e "$ATTEMPT"
mkdir "$ATTEMPT"
(set -o noclobber; date -Is > "$OPS/pilot_started")
"$PY" -B "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
    --archive "$PKG/conference_source.tar.gz" --plan "$PKG/conference_pilot_plan.json" \
    --source "$SRC" > "$ATTEMPT/source_verification.json"
"$PY" -B "$SRC/experiments/conference_evidence/prepare_runtime.py" \
    > "$ATTEMPT/asset_verification.json"
export CONFERENCE_SOURCE_COMMIT
CONFERENCE_SOURCE_COMMIT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"])' \
    "$PKG/source_manifest.json")
export PYTHONPATH="$SRC/src" PYTHONUNBUFFERED=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_CONFIG TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
"$PY" - <<'PY'
import os
cpus=len(os.sched_getaffinity(0))
assert cpus >= 8, f"Expected 8 allocated CPUs, found {cpus}"
assert len(os.environ['CONFERENCE_SOURCE_COMMIT']) == 40
print(f"ALLOCATION_CPUS={cpus}",flush=True)
PY
date -Is > "$ATTEMPT/started_at.txt"
"$PY" -B "$OPS/pilot_driver.py" --python "$PY" --source "$SRC" \
    --plan "$PKG/conference_pilot_plan.json" --output "$ATTEMPT/results" \
    --logs "$ATTEMPT/logs" --workers 5 > "$ATTEMPT/driver.log" 2>&1
date -Is > "$ATTEMPT/finished_at.txt"
printf 'PILOT_COMPLETED=%s\n' "$ATTEMPT"
