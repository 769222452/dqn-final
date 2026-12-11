#!/usr/bin/env bash
#SBATCH --job-name=v4r-dagger400
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/full_flight_dagger_400_20261210/persistent-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/full_flight_dagger_400_20261210/persistent-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/full_flight_dagger_400_20261210"
SRC="$BASE/incoming/full_flight_dagger_400_source_20261210"
HERE=experiments/v4r/full_dagger_convergence_20261210
PY="$BASE/repo/.venv/bin/python"
START=$(date +%s)
printf '%s\n' "$SLURM_JOB_ID" >> "$OPS/job_chain.txt"
date -Is > "$OPS/started-${SLURM_JOB_ID}.txt"
if [[ ! -f "$OPS/results/seed_17/round_00/index.json" ]]; then
  srun --ntasks=1 --cpus-per-task=96 --cpu-bind=cores \
    bash "$BASE/deployment/rootless_exec_v2.sh" bash -c '
      set -euo pipefail
      cd "$1"
      export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
      export PYTHONPATH="$1/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
      export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
      unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
      "$2" -B "$3/bootstrap400.py"
    ' bash "$SRC" "$PY" "$OPS"
fi
while true; do
  if [[ -f "$OPS/results/done.json" ]]; then
    printf '%s\n' "COMPLETE job=$SLURM_JOB_ID" >> "$OPS/chain_status.txt"
    exit 0
  fi
  if [[ -f "$OPS/STOP" ]]; then
    printf '%s\n' "STOP_REQUESTED job=$SLURM_JOB_ID" >> "$OPS/chain_status.txt"
    exit 0
  fi
  date -Is >> "$OPS/stage-${SLURM_JOB_ID}.txt"
  set +e
  srun --ntasks=1 --cpus-per-task=96 --cpu-bind=cores \
    bash "$BASE/deployment/rootless_exec_v2.sh" bash "$SRC/$HERE/one_stage.sh"
  rc=$?
  set -e
  printf '%s\n' "$rc" >> "$OPS/stage-${SLURM_JOB_ID}.txt"
  if [[ "$rc" -ne 0 ]]; then
    printf '%s\n' "STOPPED_ON_ERROR job=$SLURM_JOB_ID exit=$rc" >> "$OPS/chain_status.txt"
    exit "$rc"
  fi
  if [[ -f "$OPS/results/done.json" ]]; then
    printf '%s\n' "COMPLETE job=$SLURM_JOB_ID" >> "$OPS/chain_status.txt"
    exit 0
  fi
  ELAPSED=$(( $(date +%s) - START ))
  if (( ELAPSED >= 64800 )); then
    sbatch --dependency="afterok:$SLURM_JOB_ID" "$OPS/persistent400.sbatch" \
      >> "$OPS/submissions.txt"
    printf '%s\n' "HANDOFF job=$SLURM_JOB_ID elapsed=$ELAPSED" >> "$OPS/chain_status.txt"
    exit 0
  fi
done
