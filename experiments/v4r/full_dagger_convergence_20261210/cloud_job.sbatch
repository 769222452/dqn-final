#!/usr/bin/env bash
#SBATCH --job-name=v4r-dagger96
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/full_flight_dagger_400_20261210/slurm-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/full_flight_dagger_400_20261210/slurm-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/full_flight_dagger_400_20261210"
SRC="$BASE/incoming/full_flight_dagger_400_source_20261210"
printf '%s\n' "$SLURM_JOB_ID" >> "$OPS/job_chain.txt"
date -Is > "$OPS/started-${SLURM_JOB_ID}.txt"
set +e
srun --ntasks=1 --cpus-per-task=96 --cpu-bind=cores \
  bash "$BASE/deployment/rootless_exec_v2.sh" bash "$SRC/experiments/v4r/full_dagger_convergence_20261210/one_stage.sh"
rc=$?
set -e
printf '%s\n' "$rc" > "$OPS/exit-${SLURM_JOB_ID}.txt"
date -Is > "$OPS/finished-${SLURM_JOB_ID}.txt"
if [[ "$rc" -ne 0 ]]; then
  printf '%s\n' "STOPPED_ON_ERROR job=$SLURM_JOB_ID exit=$rc" >> "$OPS/chain_status.txt"
  exit "$rc"
fi
if [[ -f "$OPS/results/done.json" ]]; then
  printf '%s\n' "COMPLETE job=$SLURM_JOB_ID" >> "$OPS/chain_status.txt"
  exit 0
fi
if [[ -f "$OPS/STOP" ]]; then
  printf '%s\n' "STOP_REQUESTED job=$SLURM_JOB_ID" >> "$OPS/chain_status.txt"
  exit 0
fi
sbatch --dependency="afterok:$SLURM_JOB_ID" \
  "$SRC/experiments/v4r/full_dagger_convergence_20261210/cloud_job.sbatch" \
  >> "$OPS/submissions.txt"
