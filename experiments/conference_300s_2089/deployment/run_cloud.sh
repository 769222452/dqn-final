#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2089_cap300_r2_20261204"
PKG="$BASE/incoming/conference_300s_2089_cap300_r2_20261204"
SRC="$PKG/source"
PY="$BASE/repo/.venv/bin/python"
RUN="$OPS/run"
test -f "$OPS/prepared_at.txt"
test ! -e "$RUN/started-${SLURM_JOB_ID}.txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONPATH="$SRC/src:$SRC" CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
unset CF_RUNTIME TARGET_RL_CONFIG TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
"$PY" -B "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
  --archive "$PKG/conference_300s_2089_source.tar.gz" --source "$SRC" \
  > "$RUN/source_verification-${SLURM_JOB_ID}.json"
"$PY" -B "$OPS/resource_probe.py" > "$RUN/resources-${SLURM_JOB_ID}.json"
"$PY" - "$RUN/resources-${SLURM_JOB_ID}.json" <<'PY'
import os, json, sys
assert int(os.environ['SLURM_CPUS_PER_TASK']) == 48
assert len(os.sched_getaffinity(0)) >= 48, 'Fewer than 48 logical CPU units in affinity'
resources = json.load(open(sys.argv[1]))
effective = resources['effective_v2_cpu_quota']
assert effective is None or effective >= 48, 'An ancestor cgroup quota is below 48'
effective = resources['effective_v1_cpu_quota']
assert effective is None or effective >= 48, 'An ancestor v1 cgroup quota is below 48'
from pathlib import Path
p = Path('/sys/fs/cgroup/cpu.max')
if p.is_file():
    quota, period = p.read_text().split()
    assert quota == 'max' or float(quota) / float(period) >= 48, 'CPU quota below 48'
print('48_CPU_ALLOCATION_CHECK_PASS', flush=True)
PY
export CONFERENCE_SOURCE_COMMIT
CONFERENCE_SOURCE_COMMIT=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["source_commit"])' "$PKG/source_manifest.json")
PROTOCOL=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["protocol_path"])' "$PKG/source_manifest.json")
SCENARIOS=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["scenarios_path"])' "$PKG/source_manifest.json")
date -Is > "$RUN/started-${SLURM_JOB_ID}.txt"
cd "$SRC"
"$PY" -B experiments/conference_300s_2089/resume_budget.py \
  --parent "$BASE/incoming/conference_300s_2089_20261204/source/runs/conference_300s_2089_20261204" \
  --out "$SRC/runs/conference_300s_2089_cap300_r2_20261204" \
  --protocol "$SRC/$PROTOCOL" --scenarios "$SRC/$SCENARIOS" \
  > "$RUN/inheritance-${SLURM_JOB_ID}.json"
"$PY" -B experiments/conference_300s_2089/run_pipeline.py \
  --protocol "$SRC/$PROTOCOL" --scenarios "$SRC/$SCENARIOS" \
  --source-results "$BASE/deployment/conference_300s_2091_v2_20261203/formal/results/full" \
  --out "$SRC/runs/conference_300s_2089_cap300_r2_20261204" --workers 48 \
  > "$RUN/pipeline-${SLURM_JOB_ID}.log" 2>&1
date -Is > "$RUN/completed-${SLURM_JOB_ID}.txt"
