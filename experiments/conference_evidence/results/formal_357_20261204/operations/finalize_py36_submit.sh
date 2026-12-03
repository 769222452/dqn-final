#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
test "$(cat "$FORMAL/pack_retry_jobid.txt")" = 39285711
test "$(cat "$FORMAL/pack-exit-39285711.txt")" = 1
test -f "$FORMAL/analysis/CLOUD_EVIDENCE.json"
test -f "$FORMAL/analysis/ANALYSIS_PROVENANCE.json"
test ! -e "$OPS/delivery-formal-357"
test ! -e "$FORMAL/pack_py36_jobid.txt"
if find "$OPS" -maxdepth 1 -type d -name 'delivery-formal-357.building-*' | grep -q .; then
  echo 'A delivery build already exists; refusing resubmission' >&2
  exit 2
fi
if squeue -h -u t6s012851 -o '%j' | grep -Fxq conference-2091-pack; then
  echo 'Pack allocation already queued or running' >&2
  exit 2
fi
bash -n "$OPS/finalize_py36_job.sbatch"
job=$(sbatch --parsable "$OPS/finalize_py36_job.sbatch")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$FORMAL/pack_py36_jobid.txt"
printf 'PACK_PY36_JOB_ID=%s\n' "$job"
