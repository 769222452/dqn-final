set -e
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
date -Is
squeue -u t6s012851 -o '%i %j %T %C %M %R'
sacct -j 39283130 --format=JobID,JobName,State,AllocCPUS,Elapsed,ExitCode -n -P | head -8
if test -f "$OPS/exit-39283130.txt"; then printf 'EXIT='; cat "$OPS/exit-39283130.txt"; fi
if test -f "$OPS/pilot_started"; then printf 'PILOT_STARTED='; cat "$OPS/pilot_started"; fi
if test -f "$OPS/slurm-39283130.err"; then tail -n 5 "$OPS/slurm-39283130.err"; fi
RUN="$OPS/pilot-job-39283130"
if test -d "$RUN"; then
  for case in A_s00 B_s00 C_s00 D_s00_seed17 E_s00_seed17; do
    path="$RUN/results/pilot/$case"
    if test -f "$path/summary.json"; then printf '%s SUMMARY ' "$case"; python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s.get("stop"),s.get("t_end_s"),s.get("range_km"))' "$path/summary.json"; fi
    if test -f "$path/error.json"; then printf '%s ERROR ' "$case"; python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s.get("type"),s.get("message"))' "$path/error.json"; fi
    if test -f "$RUN/logs/$case.log"; then printf '%s LOG ' "$case"; tail -n 1 "$RUN/logs/$case.log"; fi
  done
fi
