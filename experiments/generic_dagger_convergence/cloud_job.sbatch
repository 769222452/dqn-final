#!/usr/bin/env bash
#SBATCH --job-name=generic-dagger-temperature
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/generic_dagger_convergence_20261210/slurm-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/generic_dagger_convergence_20261210/slurm-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/generic_dagger_convergence_20261210"
date -Is > "$OPS/started-${SLURM_JOB_ID}.txt"
set +e
srun --ntasks=1 --cpus-per-task=16 --cpu-bind=cores \
    bash "$BASE/deployment/rootless_exec_v2.sh" bash "$OPS/source/cloud_run.sh"
rc=$?
printf '%s\n' "$rc" > "$OPS/exit-${SLURM_JOB_ID}.txt"
date -Is > "$OPS/finished-${SLURM_JOB_ID}.txt"
exit "$rc"
