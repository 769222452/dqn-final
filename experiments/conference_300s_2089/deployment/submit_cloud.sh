#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2089_cap300_r2_20261204"
test -f "$OPS/prepared_at.txt"
test ! -e "$OPS/jobid.txt"
test ! -e "$OPS/submission.lock"
bash -n "$OPS/run_cloud.sh"
bash -n "$OPS/job48.sbatch"
if squeue -h -u t6s012851 -o '%j' | grep -Fxq conference-300s-2089-cap300-r2; then
  printf 'A matching retrain allocation already exists; refusing duplicate\n' >&2
  exit 2
fi
mkdir "$OPS/submission.lock"
squeue -u t6s012851 -o '%.18i %.36j %.10T %.10M %.6C %.20R' > "$OPS/preexisting_jobs.txt"
# A successful sbatch is recorded before any other operation. Failure retains
# the lock for inspection rather than risking accidental duplicate submission.
job=$(sbatch --parsable "$OPS/job48.sbatch")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$OPS/jobid.txt"
date -Is > "$OPS/submitted_at.txt"
printf 'RETRAIN_JOB_ID=%s\n' "$job"
scontrol show job "$job"
