#!/usr/bin/env bash
#SBATCH --job-name=v4r-learned-drag
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@600
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/learned_drag_independent_20261207/slurm-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/learned_drag_independent_20261207/slurm-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/learned_drag_independent_20261207"
SRC="$BASE/incoming/source_learned_drag_20261207"
scontrol show job "$SLURM_JOB_ID" > "$OPS/allocation-${SLURM_JOB_ID}.txt"
quota_read() {
    local temporary="$OPS/quota_current.${SLURM_JOB_ID}.writing"
    date +%s > "$temporary"
    timeout 40 /usr/lpp/mmfs/bin/mmlsquota -u t6s012851 --block-size auto publicfs05 >> "$temporary"
    cat "$temporary" >> "$OPS/quota_host_history.log"
    mv -- "$temporary" "$OPS/quota_current.txt"
}
quota_read
(while true; do sleep 60; quota_read || exit 1; done) &
quota_pid=$!
stop_quota_watch() { kill "$quota_pid" 2>/dev/null || true; wait "$quota_pid" 2>/dev/null || true; }
trap stop_quota_watch EXIT
srun --ntasks=1 --cpus-per-task=48 --cpu-bind=cores bash "$BASE/deployment/rootless_exec_v2.sh" bash "$SRC/experiments/v4r/learned_drag_20261207/run_cloud.sh" &
step_pid=$!
signal_driver() {
    if [[ -f "$OPS/driver.pid" ]]; then
        read -r driver_pid < "$OPS/driver.pid"
        if [[ "$driver_pid" =~ ^[0-9]+$ ]] && [[ -r "/proc/$driver_pid/cmdline" ]]; then
            if tr '\0' ' ' < "/proc/$driver_pid/cmdline" | grep -q 'v4r_learned_drag.py evaluate'; then kill -TERM "$driver_pid" 2>/dev/null || true; fi
        fi
    fi
}
trap signal_driver TERM INT
set +e
wait "$step_pid"
rc=$?
if kill -0 "$step_pid" 2>/dev/null; then wait "$step_pid"; rc=$?; fi
printf '%s\n' "$rc" > "$OPS/exit-${SLURM_JOB_ID}.txt"
date -Is > "$OPS/finished-${SLURM_JOB_ID}.txt"
exit "$rc"
