#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
FORMAL="$BASE/deployment/conference_300s_2091_v2_20261203/formal"
test "$(cat "$FORMAL/exit-39283238.txt")" = 0
test -f "$FORMAL/analysis-cancelled-39284424.txt"
if squeue -h -u t6s012851 -o '%j' | grep -Fxq conference-2091-analyze; then
  echo 'An analysis job is active; refusing upload' >&2
  exit 2
fi
test ! -e "$FORMAL/analysis"
test ! -e "$FORMAL/FORMAL_REPORT_ZH.md"
mkdir "$FORMAL/analysis"
printf 'ANALYSIS_UPLOAD_DIRECTORY_READY\n'
