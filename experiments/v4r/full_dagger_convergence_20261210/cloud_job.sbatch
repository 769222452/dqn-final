#!/usr/bin/env bash
#SBATCH --job-name=v4r-dagger48
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
: "${V4R_SRC:?set V4R_SRC}" "${V4R_OPS:?set V4R_OPS}" "${V4R_ROOTLESS_EXEC:?set V4R_ROOTLESS_EXEC}"
: "${V4R_PY:?set V4R_PY}" "${V4R_EXPECTED_COMMIT:?set V4R_EXPECTED_COMMIT}" "${SLURM_JOB_ID:?}"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ && "$V4R_OPS" -ef . ]] || {
  printf '%s\n' 'Submit from the separate V4R_OPS directory.' >&2
  exit 1
}
OPS="$V4R_OPS"
HERE="$V4R_SRC/experiments/v4r/full_dagger_convergence_20261210"
# Slurm executes a copy. Reject a queued script superseded before allocation.
cmp -s "$0" "$HERE/cloud_job.sbatch" || { echo 'Stale job script' >&2; exit 1; }
bash "$V4R_ROOTLESS_EXEC" bash "$HERE/one_stage.sh" --bind
printf '%s\n' "$SLURM_JOB_ID" >> "$OPS/job_chain.txt"
date -Is > "$OPS/started-${SLURM_JOB_ID}.txt"
set +e
srun --ntasks=1 --cpus-per-task=48 --cpu-bind=cores \
  bash "$V4R_ROOTLESS_EXEC" bash "$HERE/one_stage.sh"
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
sbatch --dependency="afterok:$SLURM_JOB_ID" --chdir="$OPS" --export=ALL \
  "$HERE/cloud_job.sbatch" >> "$OPS/submissions.txt"
