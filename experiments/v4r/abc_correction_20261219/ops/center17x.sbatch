#!/usr/bin/env bash
#SBATCH --job-name=center17x
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
umask 077
D=$SLURM_SUBMIT_DIR
OUT="${D}_results"
R=$HOME/v4r_cloud_20261203/deployment/rootless_exec_v2.sh
cd "$D"
cmp -s "$0" ops/center17x.sbatch
sha256sum --quiet -c launch.sha256
test "$(sha256sum "$R" | cut -c1-64)" = 17a5bcdfeef67df2ce9d98f961c49e5496964717fa4b01093a0ec24cda6281ae
test ! -e STOP
test ! -e "$OUT/STOP"
test ! -e "$OUT/done.json"
test -s "${D}_preflight/identity.json"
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
srun --ntasks=1 --kill-on-bad-exit=1 --cpus-per-task=96 --cpu-bind=cores bash "$R" bash "$D/ops/inside_center17x.sh" train
test -s "$OUT/done.json"
echo VERIFIED_CENTER_GEN15
