#!/usr/bin/env bash
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")/.." && pwd)
# The container sets HOME to the repo. Resolve the deployment root from this script.
H=$(cd "$D/../.." && pwd)
OUT="${D}_results"
PREP="${D}_preflight"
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
test ! -L "$OUT"
test ! -L "$PREP"
test ! -e "$OUT/STOP"
test ! -e "$OUT/done.json"
"$PY" -B - "$D" "$P" "$OUT" "$PREP" <<'PY'
from pathlib import Path
import sys
paths = [Path(x).resolve() for x in sys.argv[1:]]
for p in paths[2:]:
    for q in paths:
        if p is not q and (p.is_relative_to(q) or q.is_relative_to(p)):
            raise ValueError("output must be separate")
PY
case "$1" in
check)
    "$PY" -B train_core.py prepare --workers 96 --parent "$D/../learnarea17_07038fd_20261222_results" --out "$PREP"
    test -s "$PREP/cohorts.json"
    test -s "$PREP/prepared.json"
    test -w "$(dirname "$OUT")"
    ;;
train)
    test "$SLURM_CPUS_PER_TASK" = 96
    test -s "$PREP/cohorts.json"
    test -s "$PREP/prepared.json"
    "$PY" -B -c 'import os; n=len(os.sched_getaffinity(0)); print("allocated",n); assert n>=96'
    frozen=$(sha256sum "$PREP/prepared.json" "$PREP/cohorts.json")
    "$PY" -B train_core.py prepare --workers 96 --parent "$D/../learnarea17_07038fd_20261222_results" --out "$PREP"
    test "$(sha256sum "$PREP/prepared.json" "$PREP/cohorts.json")" = "$frozen"
    "$PY" -B train_core.py train --workers 96 --parent "$D/../learnarea17_07038fd_20261222_results" --out "$OUT"
    cmp "$OUT/cohorts.json" "$PREP/cohorts.json"
    cmp "$OUT/identity.json" "$PREP/prepared.json"
    "$PY" -B train_core.py verify --workers 96 --parent "$D/../learnarea17_07038fd_20261222_results" --out "$OUT"
    test -s "$OUT/done.json"
    ;;
*) exit 2;;
esac
