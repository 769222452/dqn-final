#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
OUT="$OPS/analysis-input-357.tar.gz"
test "$(cat "$FORMAL/exit-39283238.txt")" = 0
test ! -e "$OUT"
test ! -e "$OUT.sha256"
cd "$FORMAL"
count=$(find results/full -type f \( -name identity.json -o -name summary.json -o -name steps.jsonl \) | wc -l)
test "$count" = 1071
find results/full -type f \( -name identity.json -o -name summary.json -o -name steps.jsonl \) -print0 |
  sort -z | tar --null -T - -czf "$OUT"
sha256sum "$OUT" > "$OUT.sha256"
printf 'ANALYSIS_SNAPSHOT_FILES=%s\n' "$count"
ls -lh "$OUT"
cat "$OUT.sha256"
