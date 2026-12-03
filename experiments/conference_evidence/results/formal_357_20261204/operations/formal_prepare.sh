#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
PKG="$BASE/incoming/conference_300s_2091_v2_20261203"
SRC="$PKG/source"
PY="$BASE/repo/.venv/bin/python"
ROOTLESS="$BASE/deployment/rootless_exec_v2.sh"
test -f "$OPS/prepared_at.txt" && test -d "$SRC"
test -f "$OPS/pilot_jobid.txt"
read -r pilot_id < "$OPS/pilot_jobid.txt"
[[ "$pilot_id" =~ ^[0-9]+$ ]]
pilot_report="$OPS/pilot-job-${pilot_id}/pilot_driver_summary.json"
test -f "$pilot_report"
bash "$ROOTLESS" "$PY" - "$pilot_report" <<'PY'
import json,sys
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text())
assert r['plan_cases']==5 and len(r['results'])==5
assert r['process_errors']==0 and all(x['summary_exists'] and not x['error_exists'] for x in r['results'])
print('PILOT_PROCESS_GATE_PASS; scientific outcomes require separate interpretation')
PY
bash "$ROOTLESS" "$PY" -B "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
    --archive "$PKG/conference_source.tar.gz" --plan "$PKG/conference_pilot_plan.json" \
    --source "$SRC" > "$OPS/formal_source_verification.json"
bash "$ROOTLESS" "$PY" -B "$OPS/verify_formal.py" \
    --formal-manifest "$PKG/formal_manifest.json" \
    --source-manifest "$PKG/source_manifest.json" --full-plan "$PKG/conference_full_plan.json" \
    > "$OPS/formal_plan_verification.json"
bash "$ROOTLESS" "$PY" -B "$SRC/experiments/conference_evidence/run_experiment.py" \
    plan --kind full --out "$OPS/regenerated_full_plan.json"
bash "$ROOTLESS" "$PY" - "$PKG/conference_full_plan.json" "$OPS/regenerated_full_plan.json" <<'PY'
import json,sys
from pathlib import Path
assert json.loads(Path(sys.argv[1]).read_text()) == json.loads(Path(sys.argv[2]).read_text())
print('FULL_PLAN_MATCH')
PY
bash "$ROOTLESS" "$PY" -B "$SRC/experiments/conference_evidence/prepare_runtime.py" \
    > "$OPS/formal_asset_verification.json"
mkdir -p "$OPS/formal"
df -h "$OPS/formal" > "$OPS/formal_disk_before.txt"
date -Is > "$OPS/formal_prepared_at.txt"
printf 'FORMAL_PREPARED_CASES=357\n'
