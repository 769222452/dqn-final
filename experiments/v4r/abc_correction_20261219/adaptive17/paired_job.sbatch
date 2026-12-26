#!/usr/bin/env bash
#SBATCH --job-name=paired17
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=1-12:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
umask 077
D=$SLURM_SUBMIT_DIR
R=$HOME/v4r_cloud_20261203/deployment/rootless_exec_v2.sh
cd "$D"
test "$#" = 1
case "$1" in fixed|morph) ;; *) exit 2 ;; esac
case "$SLURM_CPUS_PER_TASK" in 48|96) ;; *) exit 2 ;; esac
cmp -s "$0" adaptive17/paired_job.sbatch
sha256sum --quiet -c adaptive.sha256
test "$(sha256sum "$R" | cut -c1-64)" = 17a5bcdfeef67df2ce9d98f961c49e5496964717fa4b01093a0ec24cda6281ae
test ! -e STOP
sha256sum --quiet -c "check-$1.sha256"
for phase in center open map; do test ! -e "$D"_"$1"_"$phase"/STOP; done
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
srun --ntasks=1 --kill-on-bad-exit=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores bash "$R" bash "$D/adaptive17/paired_inside.sh" run "$1" "$SLURM_CPUS_PER_TASK"
test -s "$D"_"$1"_map/complete.json
