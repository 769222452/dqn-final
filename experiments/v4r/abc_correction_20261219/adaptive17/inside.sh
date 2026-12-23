#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")/.." && pwd)
H=$(cd "$D/../.." && pwd)
P=$H/deployment/l2_region_20261216/source
PY=$H/repo/.venv/bin/python
export LABEL_SRC="$P" PYTHONPATH="$D:$P/src:$P" TARGET_RL_CONFIG="$D/inputs/center17.yaml"
export ADAPTIVE17_ROOT="${D}_results"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT V4R_LOCAL_SIM
cd "$D"
sha256sum --quiet -c adaptive.sha256
test ! -e STOP
cd "$P"
test "$(git rev-parse HEAD)" = dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd
test -z "$(git status --porcelain -- src configs scripts tests experiments/v4r/paired_admission_20261216 experiments/v4r/full_dagger_convergence_20261210)"
sha256sum --quiet -c "$D/adaptive17/baselines/source.sha256"
sha256sum --quiet -c "$D/adaptive17/baselines/teacher_source.sha256"
cd "$D"
if [ "$1" = check ]; then
 "$PY" -B -m unittest -v adaptive17.test_learn adaptive17.test_space adaptive17.test_report adaptive17.test_runner
fi
"$PY" -B -m adaptive17.run "$1"
if [ "$1" = run ]; then
 "$PY" -B -m adaptive17.run verify
fi
