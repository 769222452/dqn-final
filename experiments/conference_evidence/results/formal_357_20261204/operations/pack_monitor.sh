#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
date -Is
squeue -u t6s012851 -o '%i %j %T %C %M %R'
sacct -j 39285748 --format=JobID,JobName,State,AllocCPUS,Elapsed,ExitCode -n -P | head -8
if test -f "$FORMAL/pack-exit-39285748.txt"; then printf 'PACK_EXIT='; cat "$FORMAL/pack-exit-39285748.txt"; fi
if test -f "$FORMAL/pack-39285748.out"; then printf 'PACK_OUT_TAIL\n'; tail -n 8 "$FORMAL/pack-39285748.out"; fi
if test -f "$FORMAL/pack-39285748.err"; then printf 'PACK_ERR_TAIL\n'; tail -n 8 "$FORMAL/pack-39285748.err"; fi
if test -d "$OPS/delivery-formal-357"; then
  printf 'DELIVERY_FILES='; find "$OPS/delivery-formal-357" -type f | wc -l
  du -sh "$OPS/delivery-formal-357"
fi
for stage in "$OPS"/delivery-formal-357.building-*; do
  if test -d "$stage"; then
    printf 'BUILDING=%s SHARDS=' "${stage##*/}"
    find "$stage/shards" -type f | wc -l
    du -sh "$stage" | tail -n 1
  fi
done
