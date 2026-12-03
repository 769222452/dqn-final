#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
test "$(cat "$FORMAL/pack_jobid.txt")" = 39285616
state=$(squeue -h -j 39285616 -o '%j|%T')
test "$state" = 'conference-2091-pack|PENDING'
test ! -e "$OPS/delivery-formal-357"
test ! -e "$FORMAL/pack_retry_jobid.txt"
if find "$OPS" -maxdepth 1 -type d -name 'delivery-formal-357.building-*' | grep -q .; then
  echo 'A delivery build already exists; refusing resubmission' >&2
  exit 2
fi
bash -n "$OPS/finalize_native_job_1g.sbatch"
scancel 39285616
printf 'cancelled_at=%s\nreason=node had 2.5GB unallocated memory; initial 16GB request could not start\n' \
  "$(date -Is)" > "$FORMAL/pack-cancelled-39285616.txt"
job=$(sbatch --parsable "$OPS/finalize_native_job_1g.sbatch")
job=${job%%;*}
[[ "$job" =~ ^[0-9]+$ ]]
printf '%s\n' "$job" > "$FORMAL/pack_retry_jobid.txt"
printf 'PACK_RETRY_JOB_ID=%s\n' "$job"
