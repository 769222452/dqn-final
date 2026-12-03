#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
date -Is
squeue -u t6s012851 -o '%i %j %T %C %M %R'
sacct -j 39283238 --format=JobID,JobName,State,AllocCPUS,Elapsed,ExitCode -n -P | head -8
if test -f "$FORMAL/exit-39283238.txt"; then printf 'EXIT='; cat "$FORMAL/exit-39283238.txt"; fi
if test -f "$FORMAL/attempt-39283238/driver_summary.json"; then
  python3 - "$FORMAL/attempt-39283238/driver_summary.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print('DRIVER_SUMMARY',json.dumps(d,sort_keys=True)[:3500])
PY
fi
if test -f "$FORMAL/attempt-39283238/case_events.jsonl"; then
  python3 - "$FORMAL/attempt-39283238/case_events.jsonl" <<'PY'
import collections,json,sys
p=sys.argv[1]
events=[json.loads(x) for x in open(p) if x.strip()]
print('EVENTS',len(events),dict(collections.Counter(x.get('scientific_stop') or x.get('driver_error') for x in events)))
print('LAST_EVENTS',[(x.get('case_id'),x.get('scientific_stop'),x.get('exit_code')) for x in events[-5:]])
PY
fi
if test -d "$FORMAL/results/full"; then
  printf 'SUMMARIES='; find "$FORMAL/results/full" -name summary.json | wc -l
  printf 'ERRORS='; find "$FORMAL/results/full" -name error.json | wc -l
  printf 'PARTIAL_CASES='; find "$FORMAL/results/full" -mindepth 1 -maxdepth 1 -type d | wc -l
fi
if test -f "$FORMAL/slurm-39283238.err"; then printf 'SLURM_ERR_TAIL\n'; tail -n 6 "$FORMAL/slurm-39283238.err"; fi
df -h "$FORMAL" | tail -n 1
