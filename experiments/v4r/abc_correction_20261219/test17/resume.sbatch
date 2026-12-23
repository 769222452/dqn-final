#!/usr/bin/env bash
#SBATCH --job-name=test17io
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
umask 077
D=$SLURM_SUBMIT_DIR
R=$HOME/v4r_cloud_20261203/deployment/rootless_exec_v2.sh
cd "$D"
cmp -s "$0" resume17/resume.sbatch
sha256sum --quiet -c resume17/transport.sha256
test "$(sha256sum "$R" | cut -c1-64)" = 17a5bcdfeef67df2ce9d98f961c49e5496964717fa4b01093a0ec24cda6281ae
test -z "$(squeue -h -u "$USER" -o %i |grep -x 39778633 || true)"
test ! -e "${D}_results/complete.json"
test -s prior_accounting.txt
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
srun --ntasks=1 --kill-on-bad-exit=1 --cpus-per-task=96 --cpu-bind=cores bash "$R" bash "$D/resume17/inside_resume.sh" run
test -s "resume_${SLURM_JOB_ID}/complete.json"
echo VERIFIED_CONTINUATION
