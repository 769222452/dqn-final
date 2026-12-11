#!/usr/bin/env bash
#SBATCH --job-name=v4r-cert-diag
#SBATCH --partition=v6_384
#SBATCH --account=bscc-t6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/cert_diag_v12_20261211/replay-%j.out
#SBATCH --error=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203/deployment/cert_diag_v12_20261211/replay-%j.err
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
D="$BASE/deployment/cert_diag_v12_20261211"
srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores bash "$BASE/deployment/rootless_exec_v2.sh" bash "$D/run.sh"
