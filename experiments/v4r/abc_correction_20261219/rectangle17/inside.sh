#!/usr/bin/env bash
set -euo pipefail
umask 077
Q=$(cd "$(dirname "$0")" && pwd)
H="$HOME/v4r_cloud_20261203"
D="$H/deployment/adaptive17_open_66d085e0f626"
P="$H/deployment/l2_region_20261216/source"
PY=$H/repo/.venv/bin/python
export LABEL_SRC="$P" PYTHONPATH="$D:$P/src:$P" TARGET_RL_CONFIG="$D/inputs/center17.yaml"
export ADAPTIVE17_PROFILE=center ADAPTIVE17_OPEN=1 ADAPTIVE17_ROOT="${Q}_survey"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT V4R_LOCAL_SIM
case "$1" in check|run|verify) ;; *) exit 2;; esac
cd "$Q"
sha256sum --quiet -c survey.sha256
test ! -e STOP
test ! -e "$ADAPTIVE17_ROOT/STOP"
cd "$P"
test "$(git rev-parse HEAD)" = dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd
test -z "$(git status --porcelain -- src configs scripts tests experiments/v4r/paired_admission_20261216 experiments/v4r/full_dagger_convergence_20261210)"
sha256sum --quiet -c "$D/adaptive17/baselines/source.sha256"
sha256sum --quiet -c "$D/adaptive17/baselines/teacher_source.sha256"
cd "$D"
sha256sum --quiet -c adaptive.sha256
sha256sum --quiet -c precheck.sha256
test "$(cat DRIVER_COMMIT)" = 66d085e0f62610b3351ec9464d77d41482eb0152
test "$(cat started-39802687/exit)" = 1
grep -q 'Disk quota exceeded' slurm-39802687.err
sha256sum --quiet -c resume.once/first.sha256
resumed=$(cut -d';' -f1 resume.id)
[[ "$resumed" =~ ^[0-9]+$ && "$resumed" != 39802687 ]]
test "$(cat "started-$resumed/exit")" = 0
grep -qx VERIFIED_ADAPTIVE17 "slurm-$resumed.out"
if [ "$1" = check ]; then
  "$PY" -B "$Q/test_rectangle.py"
fi
"$PY" -B "$Q/rectangle.py" "$1" "${D}_open"
if [ "$1" = run ]; then
  "$PY" -B "$Q/rectangle.py" verify "${D}_open"
fi
