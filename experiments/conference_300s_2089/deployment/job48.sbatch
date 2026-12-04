#!/usr/bin/env bash
#SBATCH --job-name=conference-300s-2089-cap300-r2
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2089_cap300_r2_20261204/run/slurm-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2089_cap300_r2_20261204/run/slurm-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2089_cap300_r2_20261204"
finish() {
  rc=$?
  printf '%s\n' "$rc" > "$OPS/run/exit-${SLURM_JOB_ID}.txt"
  date -Is > "$OPS/run/finished-${SLURM_JOB_ID}.txt"
  exit "$rc"
}
trap 'exit 143' TERM
trap 'exit 130' INT
trap finish EXIT
scontrol show job "$SLURM_JOB_ID" > "$OPS/run/allocation-${SLURM_JOB_ID}.txt"
lscpu -e=CPU,CORE,SOCKET,ONLINE > "$OPS/run/topology-${SLURM_JOB_ID}.txt"
df -hT "$OPS" > "$OPS/run/filesystem-${SLURM_JOB_ID}.txt"
srun --ntasks=1 --cpus-per-task=48 --cpu-bind=cores --kill-on-bad-exit=1 \
  bash "$BASE/deployment/rootless_exec_v2.sh" bash "$OPS/run_cloud.sh"
