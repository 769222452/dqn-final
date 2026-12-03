#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
test "$(cat "$FORMAL/exit-39283238.txt")" = 0
test "$(cat "$FORMAL/analysis_jobid.txt")" = 39284411
test "$(cat "$FORMAL/analysis-exit-39284411.txt")" = 1
test ! -e "$FORMAL/analysis"
test ! -e "$FORMAL/FORMAL_REPORT_ZH.md"
test ! -e "$FORMAL/analysis_retry_jobid.txt"
if squeue -h -u t6s012851 -o '%j' | grep -Fxq conference-2091-analyze; then
  echo 'Analysis allocation already queued or running' >&2
  exit 2
fi
bash -n "$OPS/formal_analysis_job_m3ca0702.sbatch"
job=$(sbatch --parsable "$OPS/formal_analysis_job_m3ca0702.sbatch")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$FORMAL/analysis_retry_jobid.txt"
printf 'ANALYSIS_RETRY_JOB_ID=%s\n' "$job"
