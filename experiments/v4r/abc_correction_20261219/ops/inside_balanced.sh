#!/usr/bin/env bash
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")/.." && pwd)
# The container sets HOME to the repo. Resolve the deployment root from this script.
H=$(cd "$D/../.." && pwd)
P=$H/deployment/l2_region_20261216/source
PY=$H/repo/.venv/bin/python
export LABEL_SRC="$P" PYTHONPATH="$D:$P/src:$P" TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT V4R_LOCAL_SIM
cd "$D"
sha256sum --quiet -c launch.sha256
test ! -e STOP
cd "$P"
test "$(git rev-parse HEAD)" = dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd
test -z "$(git status --porcelain -- src configs scripts tests experiments/v4r/paired_admission_20261216 experiments/v4r/full_dagger_convergence_20261210)"
sha256sum --quiet -c "$D/inputs/source.sha256"
sha256sum --quiet -c "$D/inputs/teacher_source.sha256"
cd "$D"
case "$1" in
check)
    "$PY" -B train_balanced.py check --profile full --workers 44
    ;;
train)
    test "$SLURM_CPUS_PER_TASK" = 48
    "$PY" -B -c 'import os; n=len(os.sched_getaffinity(0)); print("allocated",n); assert n>=48'
    "$PY" -B train_balanced.py train --profile full --workers 44 --out "$D/results"
    "$PY" -B train_balanced.py verify --profile full --workers 44 --out "$D/results"
    ;;
*) exit 2;;
esac
