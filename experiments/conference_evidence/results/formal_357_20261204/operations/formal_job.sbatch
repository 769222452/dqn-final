#!/usr/bin/env bash
#SBATCH --job-name=conference-2091-v2-formal
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/formal/slurm-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/formal/slurm-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
scontrol show job "$SLURM_JOB_ID" > "$FORMAL/allocation-${SLURM_JOB_ID}.txt"
set +e
srun --ntasks=1 --cpus-per-task=32 --cpu-bind=cores \
    bash "$BASE/deployment/rootless_exec_v2.sh" bash "$OPS/formal_run.sh"
rc=$?
printf '%s\n' "$rc" > "$FORMAL/exit-${SLURM_JOB_ID}.txt"
date -Is > "$FORMAL/job_finished-${SLURM_JOB_ID}.txt"
exit "$rc"
