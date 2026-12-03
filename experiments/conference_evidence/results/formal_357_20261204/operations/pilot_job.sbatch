#!/usr/bin/env bash
#SBATCH --job-name=conference-2091-v2-pilot
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/slurm-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/slurm-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
scontrol show job "$SLURM_JOB_ID" > "$OPS/allocation-${SLURM_JOB_ID}.txt"
set +e
srun --ntasks=1 --cpus-per-task=8 --cpu-bind=cores \
    bash "$BASE/deployment/rootless_exec_v2.sh" bash "$OPS/pilot_run.sh"
rc=$?
printf '%s\n' "$rc" > "$OPS/exit-${SLURM_JOB_ID}.txt"
date -Is > "$OPS/job_finished-${SLURM_JOB_ID}.txt"
exit "$rc"
