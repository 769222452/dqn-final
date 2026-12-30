#!/usr/bin/env bash
#SBATCH --job-name=sel32_17_m48
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
umask 077
D=$SLURM_SUBMIT_DIR
R=$HOME/v4r_cloud_20261203/deployment/rootless_exec_v2.sh
cd "$D"

test "$SLURM_CPUS_PER_TASK" = 48
test "$#" = 1
test "$(sha256sum bundle.sha256 | cut -c1-64)" = "$1"
cmp -s "$0" compare.sbatch
sha256sum --quiet -c bundle.sha256
test "$(sha256sum "$R"|cut -c1-64)" = 17a5bcdfeef67df2ce9d98f961c49e5496964717fa4b01093a0ec24cda6281ae
test ! -e STOP
test ! -e result/STOP
test ! -e result/complete.json
mkdir -p result
mkdir "started-$SLURM_JOB_ID"
date -Is >"started-$SLURM_JOB_ID/time"
finish(){
 rc=$?
 trap - EXIT
 echo "$rc" >"started-$SLURM_JOB_ID/exit"
 date -Is >"started-$SLURM_JOB_ID/end"
 exit "$rc"
}
trap finish EXIT
echo "SEL32_START $SLURM_JOB_ID $1 $(date -Is)"
srun --ntasks=1 --kill-on-bad-exit=1 --cpus-per-task=48 --cpu-bind=cores bash "$R" bash "$D/inside.sh" run morph 48
test -s result/complete.json
echo "SEL32_DONE $SLURM_JOB_ID $(date -Is)"
