#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/generic_dagger_convergence_20261210"
SRC="$OPS/source"
PY="$BASE/repo/.venv/bin/python"
cd "$SRC"
sha256sum -c source.sha256
"$PY" --version
"$PY" -c 'import numpy, matplotlib; print("numpy", numpy.__version__, "matplotlib", matplotlib.__version__)'
"$PY" -m unittest discover -s "$SRC" -p 'test_*.py' -v
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
"$PY" -B "$SRC/run.py" --seed-workers 5 --out "$OPS/results"
