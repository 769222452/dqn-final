#!/usr/bin/env bash
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")/.." && pwd)
H=$(cd "$D/../.." && pwd)
P=$H/deployment/l2_region_20261216/source
PY=$H/repo/.venv/bin/python
export LABEL_SRC="$P" PYTHONPATH="$D:$P/src:$P" TARGET_RL_CONFIG="$D/inputs/center17.yaml"
export ARS17_ROOT="${D}_results"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT V4R_LOCAL_SIM
cd "$D"
sha256sum --quiet -c launch.sha256
test ! -e STOP
test ! -e "$ARS17_ROOT/complete.json"
cd "$P"
test "$(git rev-parse HEAD)" = dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd
test -z "$(git status --porcelain -- src configs scripts tests experiments/v4r/paired_admission_20261216 experiments/v4r/full_dagger_convergence_20261210)"
sha256sum --quiet -c "$D/inputs/source.sha256"
sha256sum --quiet -c "$D/inputs/teacher_source.sha256"
cd "$D"
sha256sum --quiet -c checkpoint.sha256
sha256sum --quiet -c early.sha256
sha256sum --quiet -c gates.sha256
sha256sum --quiet -c confirm.sha256
sha256sum --quiet -c test17.sha256
export TEST17_ROOT="$ARS17_ROOT"
export GATES17_ROOT="$ARS17_ROOT" EARLY17_ROOT="$D/_disabled"
sha256sum --quiet -c course17.sha256
export TEST17_ROOT="$D/_disabled" COURSE17_ROOT="${D}_results"
if [ "$1" = check ];then
 "$PY" -B -m unittest -v course17.checks test17.checks gates17.checks
fi
"$PY" -B -m course17.runner "$1"