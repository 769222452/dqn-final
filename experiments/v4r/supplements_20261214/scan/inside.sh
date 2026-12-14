#!/usr/bin/env bash
set -euo pipefail
B="${V4R_CLUSTER_ROOT:?set V4R_CLUSTER_ROOT}"
OLD="$B/deployment/v4r_dagger48_eb80a4c_20261212"
SRC="$B/incoming/v4r_dagger48_ee9cdf0_20261212_v4"
OPS="$B/deployment/v4r_reach5000_eb80a4c_20261214"
ROOTLESS="$B/deployment/rootless_exec_v2.sh"
PY="$B/repo/.venv/bin/python"
COMMIT=eb80a4c2300c3b4a03027e4e57617ae98ae38067
PREV=39528161

cd "$SRC"
export REACH_SRC="$SRC" REACH_PREVIOUS="$OLD"
export REACH_CJK="$OPS/wqy-microhei.ttc"
export MPLBACKEND=Agg MPLCONFIGDIR="$OPS/mpl-cache"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
test "$(git rev-parse HEAD)" = "$COMMIT"
test -z "$(git status --porcelain --untracked-files=normal)"
test "$(sha256sum "$REACH_CJK" | cut -c1-64)" = e4bca8df123ce01b104780f576ea1a58b9a5ff1662a91124b6d3180cb6c88212
(cd "$OPS/scan" && sha256sum --quiet -c SHA256SUMS)
if [[ "$1" == --preflight ]]; then
  "$PY" -B -c 'import sys;sys.path.insert(0,sys.argv[1]);from plots import init_font;print("FONT",init_font())' "$OPS/scan"
fi
exec "$PY" -B "$OPS/scan/runner.py" "$1"
