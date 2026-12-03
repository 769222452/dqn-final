#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
FORMAL="$BASE/deployment/conference_300s_2091_v2_20261203/formal"
date -Is
squeue -u t6s012851 -o '%i %j %T %C %M %R'
sacct -j 39284424 --format=JobID,JobName,State,AllocCPUS,Elapsed,ExitCode -n -P | head -8
if test -f "$FORMAL/analysis-exit-39284424.txt"; then printf 'ANALYSIS_EXIT='; cat "$FORMAL/analysis-exit-39284424.txt"; fi
if test -f "$FORMAL/analysis-39284424.out"; then printf 'ANALYSIS_OUT_TAIL\n'; tail -n 8 "$FORMAL/analysis-39284424.out"; fi
if test -f "$FORMAL/analysis-39284424.err"; then printf 'ANALYSIS_ERR_TAIL\n'; tail -n 8 "$FORMAL/analysis-39284424.err"; fi
if test -d "$FORMAL/analysis"; then printf 'ANALYSIS_FILES='; find "$FORMAL/analysis" -type f | wc -l; fi
if test -f "$FORMAL/FORMAL_REPORT_ZH.md"; then wc -l "$FORMAL/FORMAL_REPORT_ZH.md"; fi
