#!/usr/bin/env bash
#SBATCH --job-name=v4r-day
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@2100
#SBATCH --output=v4r-day-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
export CPU_BUDGET="$SLURM_CPUS_PER_TASK"
export WORKERS="${WORKERS:-48}"
export OUT="${OUT:-runs/v4r_day_20261203}"
exec bash scripts/run_v4r_day.sh
