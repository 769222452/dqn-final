#!/usr/bin/env bash
#SBATCH --job-name=v4r-r5000
#SBATCH --partition=v6_384
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
B="${V4R_CLUSTER_ROOT:?set V4R_CLUSTER_ROOT}"
OLD="$B/deployment/v4r_dagger48_eb80a4c_20261212"
SRC="$B/incoming/v4r_dagger48_ee9cdf0_20261212_v4"
OPS="$B/deployment/v4r_reach5000_eb80a4c_20261214"
ROOTLESS="$B/deployment/rootless_exec_v2.sh"
PY="$B/repo/.venv/bin/python"
COMMIT=eb80a4c2300c3b4a03027e4e57617ae98ae38067
PREV=39528161

test "$SLURM_CPUS_PER_TASK" = 48
test "$PWD" -ef "$OPS"
test ! -e "$OPS/STOP"
test ! -f "$OPS/results/done.json"
test -f "$OLD/results/identity.json"
test "$(sha256sum "$ROOTLESS" | cut -c1-64)" = 17a5bcdfeef67df2ce9d98f961c49e5496964717fa4b01093a0ec24cda6281ae
cmp -s "$0" "$OPS/scan/run.sbatch"
exec 9>"$OPS/.running"
flock -n 9 || { echo 'Existing scan is active' >&2; exit 1; }
date -Is > "$OPS/started-$SLURM_JOB_ID.txt"
printf '%s\n' "$SLURM_JOB_ID" >> "$OPS/jobs.txt"
set +e
srun --ntasks=1 --cpus-per-task=48 --cpu-bind=cores bash "$ROOTLESS" bash "$OPS/scan/inside.sh" --run
rc=$?
set -e
printf '%s\n' "$rc" > "$OPS/exit-$SLURM_JOB_ID.txt"
date -Is > "$OPS/finished-$SLURM_JOB_ID.txt"
exit "$rc"
