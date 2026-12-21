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
echo '198874f66ef3707938f531686edd91b080cdd9a226c1e22dbcdbfee65eec4fc1  ../l2_fields_20261221.bin' | sha256sum --quiet -c -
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
    "$PY" -B train_balanced.py prepare --profile full --workers 44 --out "$PREP"
    test -s "$PREP/cohorts.json"
    test -s "$PREP/prepared.json"
    "$PY" -B - "$PREP" <<'PY'
import sys,json,numpy as np
from pathlib import Path
from target_rl.scenario import density_field,scenario
root=Path(sys.argv[1])
meta=json.loads((root/'prepared.json').read_bytes())
design=json.loads((root/'cohorts.json').read_bytes())
assert meta['design']['plan']['roles']==['fixed','morph'] and meta['test_access'] is False
assert len(design['train'][0])==len(design['dev'])==800
f=np.fromfile('../l2_fields_20261221.bin',dtype='<f8').reshape(860,641)
cases=design['train'][0]+design['dev']
for row,old in zip(cases[::2],f[60:],strict=True):
    sc=scenario('L2',row['scenario']['seed'],meta['config'])
    assert np.array_equal(density_field(sc,meta['config'])[1],old)
print('L2_FIELDS_EXACT',len(cases)//2,flush=True)
PY
    test -w "$(dirname "$OUT")"
    ;;
train)
    test "$SLURM_CPUS_PER_TASK" = 48
    test -s "$PREP/cohorts.json"
    test -s "$PREP/prepared.json"
    "$PY" -B -c 'import os; n=len(os.sched_getaffinity(0)); print("allocated",n); assert n>=48'
    "$PY" -B train_balanced.py prepare --profile full --workers 44 --out "$PREP"
    "$PY" -B train_balanced.py train --profile full --workers 44 --out "$OUT"
    cmp "$OUT/cohorts.json" "$PREP/cohorts.json"
    cmp "$OUT/identity.json" "$PREP/prepared.json"
    "$PY" -B train_balanced.py verify --profile full --workers 44 --out "$OUT"
    ;;
*) exit 2;;
esac
