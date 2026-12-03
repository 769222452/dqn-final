#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
test -f "$OPS/prepared_at.txt"
test ! -e "$OPS/pilot_jobid.txt"
test ! -e "$OPS/pilot_started"
bash -n "$OPS/pilot_run.sh"
bash -n "$OPS/pilot_job.sbatch"
if squeue -h -u t6s012851 -o '%j' | grep -Fxq conference-2091-v2-pilot; then
    echo 'Matching pilot job is already active; refusing duplicate' >&2
    exit 2
fi
# This job uses only eight CPUs and an independent source/output path. The
# account's recorded CPU quota is 96; Slurm enforces actual scheduling limits.
# Do not alter the already-running or queued V4R jobs.
active=$(squeue -h -u t6s012851 -o '%i %j %t %C')
printf 'PREEXISTING_JOBS\n%s\n' "$active"
job=$(sbatch --parsable "$OPS/pilot_job.sbatch")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$OPS/pilot_jobid.txt"
date -Is > "$OPS/pilot_submitted_at.txt"
printf 'PILOT_JOB_ID=%s\n' "$job"
scontrol show job "$job"
