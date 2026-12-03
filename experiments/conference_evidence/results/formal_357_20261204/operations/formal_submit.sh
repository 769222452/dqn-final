#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
PY="$BASE/repo/.venv/bin/python"
ROOTLESS="$BASE/deployment/rootless_exec_v2.sh"
test -f "$OPS/formal_prepared_at.txt"
test -d "$FORMAL"
bash -n "$OPS/formal_run.sh"
bash -n "$OPS/formal_job.sbatch"
if squeue -h -u t6s012851 -o '%j' | grep -Fxq conference-2091-v2-formal; then
    echo 'A formal allocation is already queued/running; refusing duplicate' >&2
    exit 2
fi
if [[ -s "$FORMAL/submissions.jsonl" ]]; then
    previous=$(bash "$ROOTLESS" "$PY" -c 'import json,sys; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])["job_id"])' \
        "$FORMAL/submissions.jsonl")
    [[ "$previous" =~ ^[0-9]+$ ]]
    test -f "$FORMAL/exit-${previous}.txt" && test -f "$FORMAL/attempt-${previous}/driver_summary.json" || {
        echo 'Previous formal job has no exit code/driver summary; inspect before resubmission' >&2
        exit 2
    }
    read -r prior_exit < "$FORMAL/exit-${previous}.txt"
    [[ "$prior_exit" == 0 ]] || {
        printf 'Previous formal job %s exited %s; inspect before resubmission\n' "$previous" "$prior_exit" >&2
        exit 2
    }
    status=$(bash "$ROOTLESS" "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' \
        "$FORMAL/attempt-${previous}/driver_summary.json")
    [[ "$status" == NEEDS_CONTINUATION ]] || {
        printf 'Prior formal status is %s; review blocked/complete cases before any new allocation\n' "$status" >&2
        exit 2
    }
fi
active=$(squeue -h -u t6s012851 -o '%i %j %t %C')
printf 'PREEXISTING_JOBS\n%s\n' "$active"
commit=$(bash "$ROOTLESS" "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_commit"])' \
    "$BASE/incoming/conference_300s_2091_v2_20261203/formal_manifest.json")
job=$(sbatch --parsable "$OPS/formal_job.sbatch")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf '{"job_id":"%s","submitted_at":"%s","source_commit":"%s"}\n' \
    "$job" "$(date -Is)" "$commit" \
    >> "$FORMAL/submissions.jsonl"
printf 'FORMAL_JOB_ID=%s\n' "$job"
scontrol show job "$job"
