#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ $# == 1 ]] || exit 2
D=$(cd "$(dirname "$0")/.." && pwd -P)
# HOME is changed by rootless_exec_v2. Resolve paths from the deployment.
H=$(cd "$D/../.." && pwd -P)
P=$H/deployment/l2_region_20261216/source
PY=$H/repo/.venv/bin/python
A=$D/abc_correction_20261219
W=$D/return_study_20261221
PREP=${D}_preflight
OUT=${D}_results

export LABEL_SRC="$P" PYTHONPATH="$W:$A:$P/src:$P" TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT V4R_LOCAL_SIM

cd "$D"
sha256sum --quiet -c launch.sha256
test ! -e STOP
test ! -L "$PREP"
test ! -L "$OUT"
test ! -e "$OUT/STOP"
test ! -e "$OUT/done.json"
test -s return_cross/policy_v12.json
test -s return_cross/policy_v01.json
cd "$P"
test "$(git rev-parse HEAD)" = dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd
dirty=$(git status --porcelain -- src configs scripts tests experiments/v4r/paired_admission_20261216 experiments/v4r/full_dagger_convergence_20261210)
test -z "$dirty"
sha256sum --quiet -c "$A/inputs/source.sha256"
sha256sum --quiet -c "$A/inputs/teacher_source.sha256"

cd "$W"
run_stage() {
    "$PY" -B predict_run.py "$1" --home "$D" --workers 48
}
case "$1" in
    check)
        test -w "$(dirname "$OUT")"
        test ! -e "$OUT"
        run_stage check
        test -s "$PREP/identity.json"
        sha256sum "$PREP/identity.json"
        echo PREDICT_CHECK_OK
        ;;
    fly|verify)
        test "${SLURM_CPUS_PER_TASK:-0}" = 48
        test -s "$PREP/identity.json"
        "$PY" -B -c 'import os; n=len(os.sched_getaffinity(0)); print("allocated",n); assert n>=48'
        if [[ -e "$OUT" ]]; then
            cmp "$PREP/identity.json" "$OUT/identity.json"
        fi
        if [[ "$1" == fly ]]; then
            run_stage fly
        fi
        test -s "$OUT/ledger.json.gz"
        cmp "$PREP/identity.json" "$OUT/identity.json"
        before=$(sha256sum "$OUT/ledger.json.gz")
        run_stage verify
        cmp "$PREP/identity.json" "$OUT/identity.json"
        test "$(sha256sum "$OUT/ledger.json.gz")" = "$before"
        echo PREDICT_VERIFY_OK
        ;;
    *) exit 2 ;;
esac
