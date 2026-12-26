#!/usr/bin/env bash
#SBATCH --job-name=ad17full
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
umask 077
D=$SLURM_SUBMIT_DIR
R=$HOME/v4r_cloud_20261203/deployment/rootless_exec_v2.sh
cd "$D"
profile=${1:-wide}
case "$profile" in
 sequential) test "$#" = 1; pre="${D}_sequential"; panel=panels.json ;;
 curriculum) test "$#" = 1; test "$SLURM_CPUS_PER_TASK" = 48; pre="${D}_curriculum"; panel=panels.json ;;
 coverage) test "$#" = 1; test "$SLURM_CPUS_PER_TASK" = 48; pre="${D}_coverage"; panel=panels.json ;;
 hybrid) test "$#" = 1; test "$SLURM_CPUS_PER_TASK" = 96; pre="${D}_hybrid"; panel=panels.json ;;
 open) test "$#" = 1; test "$SLURM_CPUS_PER_TASK" = 96; pre="${D}_open"; panel=panels.json ;;
 pilot48) test "$#" = 1; test "$SLURM_CPUS_PER_TASK" = 48; pre="${D}_pilot48"; panel=panels.json ;;
 center|wide|full) pre="${D}_results"; panel=sealed.json ;;
 refine) test "$#" = 3; pre="${D}_refined"; panel=panels.json ;;
 checkpoint) test "$#" = 4; pre="${D}_refined"; panel=panels.json ;;
 *) exit 2 ;;
esac
done_root="$pre"
if [ "$profile" = full ]; then done_root="${D}_refined"; fi
cmp -s "$0" adaptive17/job.sbatch
sha256sum --quiet -c adaptive.sha256
test "$(sha256sum "$R" | cut -c1-64)" = 17a5bcdfeef67df2ce9d98f961c49e5496964717fa4b01093a0ec24cda6281ae
test ! -e STOP
test ! -e "$done_root/complete.json"
test ! -e "$done_root/STOP"
test -s "$pre/identity.json"
test -s "$pre/$panel"
sha256sum --quiet -c precheck.sha256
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
srun --ntasks=1 --kill-on-bad-exit=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores bash "$R" bash "$D/adaptive17/inside.sh" run "$@"
test -s "$done_root/complete.json"
echo VERIFIED_ADAPTIVE17
