#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
PKG="$BASE/incoming/conference_300s_2091_v2_20261203"
SRC="$PKG/source"
FORMAL="$OPS/formal"
RUN="$FORMAL/attempt-39283238"
PY="$BASE/repo/.venv/bin/python"
ROOTLESS="$BASE/deployment/rootless_exec_v2.sh"
test "$(cat "$FORMAL/exit-39283238.txt")" = 0
test -f "$RUN/driver_summary.json"
test ! -e "$FORMAL/analysis"
bash "$ROOTLESS" "$PY" - "$RUN/driver_summary.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['status']=='COMPLETE' and r['completed_cases']==357
assert r['blocked_cases']==0 and r['unstarted_cases']==0
print('FORMAL_DRIVER_COMPLETE_357')
PY
bash "$ROOTLESS" "$PY" -B "$SRC/experiments/conference_evidence/cloud_results.py" \
  --plan "$PKG/conference_full_plan.json" --runs "$FORMAL/results" \
  --out "$FORMAL/analysis"
bash "$ROOTLESS" "$PY" - "$FORMAL/analysis/CLOUD_EVIDENCE.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['recorded_cases']==357 and r['all_case_identity_verified']
assert len(r['cases'])==357
assert all(x['record_status'] in ('COMPLETED','TERMINAL_FAILURE') for x in r['cases'])
assert all(x['fixed_identity_status']=='VERIFIED' for x in r['cases']
           if x['group'] in ('A','B','E') and x['windows'])
assert all(len(x['windows'])==4 and all(
           w['start']['status']=='STATE_RECORDED' and w['end']['status']=='STATE_RECORDED'
           for w in x['windows']) for x in r['cases'] if x['record_status']=='COMPLETED')
from collections import Counter
print('FORMAL_ANALYSIS_357',dict(Counter(x['record_status'] for x in r['cases'])))
PY
bash "$ROOTLESS" "$PY" -B "$OPS/write_formal_report.py" \
  --analysis "$FORMAL/analysis/CLOUD_EVIDENCE.json" \
  --driver-summary "$RUN/driver_summary.json" \
  --out "$FORMAL/FORMAL_REPORT_ZH.md"
printf 'FORMAL_ANALYSIS_PATH=%s\n' "$FORMAL/analysis"
