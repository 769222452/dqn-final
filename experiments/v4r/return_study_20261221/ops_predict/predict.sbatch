#!/usr/bin/env bash
#SBATCH --job-name=predict17
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
D=$(pwd -P)
OUT=${D}_results
PREP=${D}_preflight
R=$HOME/v4r_cloud_20261203/deployment/rootless_exec_v2.sh
[[ $SLURM_JOB_ID =~ ^[0-9]+$ ]]
state="started-$SLURM_JOB_ID"
mkdir "$state"
locked=0
finish() {
    rc=$?
    trap - EXIT INT TERM HUP
    set +e
    printf '%s\n' "$rc" >"$state/exit"
    date -Is >"$state/end"
    if [[ $locked == 1 ]]; then rmdir predict.running; fi
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
date -Is >"$state/time"
mkdir predict.running
locked=1
cmp "$0" ops_predict/predict.sbatch
sha256sum --quiet -c launch.sha256
test "$(sha256sum "$R" | cut -c1-64)" = 17a5bcdfeef67df2ce9d98f961c49e5496964717fa4b01093a0ec24cda6281ae
test ! -L "$OUT"
test ! -L "$PREP"
test ! -e STOP
test ! -e "$OUT/STOP"
test ! -e "$OUT/done.json"
test -s "$PREP/identity.json"
sha256sum launch.sha256 "$PREP/identity.json" >"$state/inputs.sha256"
srun --ntasks=1 --kill-on-bad-exit=1 --cpus-per-task=48 --cpu-bind=cores \
    bash "$R" bash "$D/ops_predict/inside.sh" fly
sha256sum --quiet -c "$state/inputs.sha256"
sha256sum --quiet -c launch.sha256
cmp "$PREP/identity.json" "$OUT/identity.json"
test -s "$OUT/ledger.json.gz"
test ! -e STOP
test ! -e "$OUT/STOP"
identity=$(sha256sum "$OUT/identity.json" | cut -c1-64)
ledger=$(sha256sum "$OUT/ledger.json.gz" | cut -c1-64)
printf '{"status":"VERIFIED","job_id":"%s","identity_sha256":"%s","ledger_sha256":"%s"}\n' \
    "$SLURM_JOB_ID" "$identity" "$ledger" >"$state/verified.json"
# Publish only after verification. A hard link cannot overwrite a prior receipt.
ln -T "$state/verified.json" "$OUT/done.json"
echo VERIFIED_PREDICT
