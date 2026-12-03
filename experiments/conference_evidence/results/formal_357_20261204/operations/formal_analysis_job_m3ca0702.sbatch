#!/usr/bin/env bash
#SBATCH --job-name=conference-2091-analyze
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --nodelist=m3ca0702
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/formal/analysis-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/formal/analysis-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
set +e
srun --ntasks=1 --cpus-per-task=8 --cpu-bind=cores \
  bash "$BASE/deployment/rootless_exec_v2.sh" bash "$OPS/formal_analyze.sh"
rc=$?
printf '%s\n' "$rc" > "$FORMAL/analysis-exit-${SLURM_JOB_ID}.txt"
date -Is > "$FORMAL/analysis-finished-${SLURM_JOB_ID}.txt"
exit "$rc"
