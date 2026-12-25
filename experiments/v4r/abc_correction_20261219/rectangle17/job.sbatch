#!/usr/bin/env bash
#SBATCH --job-name=rect17u100
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
R="$HOME/v4r_cloud_20261203/deployment/rootless_exec_v2.sh"
cmp -s "$0" job.sbatch
sha256sum --quiet -c survey.sha256
sha256sum --quiet -c precheck.sha256
test "$(sha256sum "$R" | cut -c1-64)" = 17a5bcdfeef67df2ce9d98f961c49e5496964717fa4b01093a0ec24cda6281ae
test "$SLURM_CPUS_PER_TASK" = 96
test ! -e STOP
test ! -e "${PWD}_survey/STOP"
test ! -e "${PWD}_survey/complete.json"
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
srun --ntasks=1 --kill-on-bad-exit=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores bash "$R" bash "$PWD/inside.sh" run
test -s "${PWD}_survey/complete.json"
echo VERIFIED_RECTANGLE17
