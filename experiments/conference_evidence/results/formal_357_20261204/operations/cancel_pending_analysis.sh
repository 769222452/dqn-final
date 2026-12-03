#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
FORMAL="$BASE/deployment/conference_300s_2091_v2_20261203/formal"
state=$(squeue -h -j 39284424 -o '%j|%T')
test "$state" = 'conference-2091-analyze|PENDING'
test ! -e "$FORMAL/analysis"
test ! -e "$FORMAL/FORMAL_REPORT_ZH.md"
test ! -e "$FORMAL/analysis-cancelled-39284424.txt"
scancel 39284424
printf 'cancelled_at=%s\nreason=independent local analysis completed and verified while this compatible-node job remained pending\n' \
  "$(date -Is)" > "$FORMAL/analysis-cancelled-39284424.txt"
sacct -j 39284424 --format=JobID,JobName,State,ExitCode -n -P | head -4
