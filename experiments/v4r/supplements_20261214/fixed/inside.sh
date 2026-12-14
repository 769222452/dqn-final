set -euo pipefail
B="${V4R_CLUSTER_ROOT:?set V4R_CLUSTER_ROOT}"
OLD="$B/deployment/v4r_dagger48_eb80a4c_20261212"
SRC="$B/incoming/v4r_dagger48_ee9cdf0_20261212_v4"
OPS="$B/deployment/v4r_fixed_s17_eb80a4c_20261214"
ROOTLESS="$B/deployment/rootless_exec_v2.sh"
PY="$B/repo/.venv/bin/python"
COMMIT=eb80a4c2300c3b4a03027e4e57617ae98ae38067
cd "$SRC"
export V4R_SOURCE="$SRC" V4R_REFERENCE="$OLD/results" FIXED_OPS="$OPS"
export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
export PYTHONPATH="$SRC/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT V4R_LOCAL_SIM
test "$(git rev-parse HEAD)" = "$COMMIT"
test -z "$(git status --porcelain --untracked-files=normal)"
(cd "$OPS/fixed" && sha256sum --quiet -c SHA256SUMS)
case "$1" in
    --check) exec "$PY" -B "$OPS/fixed/run.py" ;;
    --run)
        "$PY" -B "$OPS/fixed/tests_fixed.py"
        exec "$PY" -B "$OPS/fixed/run.py" --run ;;
    *) exit 2 ;;
esac
