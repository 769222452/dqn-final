#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2089_cap300_r2_20261204"
RESULTS="$BASE/incoming/conference_300s_2089_cap300_r2_20261204/source/runs/conference_300s_2089_cap300_r2_20261204"
date -Is
df -hT "$OPS"
if ! test -f "$OPS/jobid.txt"; then
  printf 'NO_RETRAIN_JOB_RECORDED\n'
  exit 0
fi
job=$(cat "$OPS/jobid.txt")
[[ "$job" =~ ^[0-9]+$ ]]
squeue -j "$job" -o '%.18i %.36j %.10T %.10M %.6C %.20R'
sacct -j "$job" --format=JobID,JobName,State,Elapsed,AllocCPUS,MaxRSS,ExitCode -P
if test -f "$OPS/run/exit-${job}.txt"; then
  printf 'EXIT_CODE='
  cat "$OPS/run/exit-${job}.txt"
fi
for p in "$OPS/run/pipeline-${job}.log" "$OPS/run/slurm-${job}.err"; do
  if test -f "$p"; then
    printf '\nLOG=%s\n' "$p"
    tail -n 25 "$p"
  fi
done
for p in "$RESULTS/PIPELINE.json" "$RESULTS/REPORT_SUMMARY.json" "$RESULTS/report/REPORT_SUMMARY.json"; do
  if test -f "$p"; then
    printf '\nSTATE=%s\n' "$p"
    head -n 25 "$p"
  fi
done
