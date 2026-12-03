#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
test "$(cat "$FORMAL/exit-39283238.txt")" = 0
test -f "$FORMAL/analysis/CLOUD_EVIDENCE.json"
test -f "$FORMAL/analysis/ANALYSIS_PROVENANCE.json"
test -f "$FORMAL/FORMAL_REPORT_ZH.md"
test ! -e "$OPS/delivery-formal-357"
test ! -e "$FORMAL/pack_jobid.txt"
if squeue -h -u t6s012851 -o '%j' | grep -Fxq conference-2091-pack; then
  echo 'Pack allocation already queued or running' >&2
  exit 2
fi
bash -n "$OPS/finalize_native_job.sbatch"
job=$(sbatch --parsable "$OPS/finalize_native_job.sbatch")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$FORMAL/pack_jobid.txt"
printf 'PACK_JOB_ID=%s\n' "$job"
