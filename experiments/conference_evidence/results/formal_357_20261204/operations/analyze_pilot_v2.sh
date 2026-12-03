#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
SRC="$BASE/incoming/conference_300s_2091_v2_20261203/source"
PLAN="$BASE/incoming/conference_300s_2091_v2_20261203/conference_pilot_plan.json"
RUN="$OPS/pilot-job-39283130"
PY="$BASE/repo/.venv/bin/python"
ROOTLESS="$BASE/deployment/rootless_exec_v2.sh"
test -f "$OPS/exit-39283130.txt"
test "$(cat "$OPS/exit-39283130.txt")" = 0
test -f "$RUN/pilot_driver_summary.json"
test ! -e "$RUN/analysis"
bash "$ROOTLESS" "$PY" -B "$SRC/experiments/conference_evidence/cloud_results.py" \
  --plan "$PLAN" --runs "$RUN/results" --out "$RUN/analysis"
bash "$ROOTLESS" "$PY" - "$RUN" <<'PY'
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
driver = json.loads((run / 'pilot_driver_summary.json').read_text())
report = json.loads((run / 'analysis/CLOUD_EVIDENCE.json').read_text())
assert driver['plan_cases'] == 5 and driver['process_errors'] == 0
assert report['all_case_identity_verified']
assert report['recorded_cases'] == 5
for row in report['cases']:
    case_id = row['case_id']
    case = run / 'results/pilot' / case_id
    summary = json.loads((case / 'summary.json').read_text())
    assert not (case / 'error.json').exists(), case_id
    assert row['record_status'] == 'COMPLETED', (case_id, row['record_status'])
    assert summary['stop'] == 'SUCCESS' and summary['t_end_s'] == 1200, (case_id, summary['stop'])
    assert len(summary['terminal_state']) == 4, case_id
    assert all(w['start']['status'] == 'STATE_RECORDED' and
               w['end']['status'] == 'STATE_RECORDED' for w in row['windows']), case_id
    if row['group'] in ('A', 'B', 'E'):
        assert row['fixed_identity_status'] == 'VERIFIED', case_id
    steps = [json.loads(x) for x in (case / 'steps.jsonl').read_text().splitlines()]
    assert len(steps) == 400, case_id
    assert all('state_end' in x and len(x['state_end']) == 4 for x in steps), case_id
    print(case_id, summary['stop'], summary['range_km'], len(steps),
          row['fixed_identity_status'])
print('PILOT_V2_PASS')
PY
