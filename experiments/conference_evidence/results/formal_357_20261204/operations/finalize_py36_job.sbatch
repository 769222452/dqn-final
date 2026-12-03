#!/usr/bin/env bash
#SBATCH --job-name=conference-2091-pack
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --nodelist=m3ca0503
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/formal/pack-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/conference_300s_2091_v2_20261203/formal/pack-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
PKG="$BASE/incoming/conference_300s_2091_v2_20261203"
FORMAL="$OPS/formal"
python3 --version
set +e
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
  python3 -B "$OPS/finalize_formal_py36.py" \
  --ops "$OPS" --incoming "$PKG" --out "$OPS/delivery-formal-357"
rc=$?
printf '%s\n' "$rc" > "$FORMAL/pack-exit-${SLURM_JOB_ID}.txt"
date -Is > "$FORMAL/pack-finished-${SLURM_JOB_ID}.txt"
exit "$rc"
