#!/usr/bin/env bash
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")/.." && pwd)
H=$(cd "$D/../.." && pwd)
P=$H/deployment/pair48_cert_8a226cd
PY=$H/repo/.venv/bin/python
test "$#" = 3
case "$3" in 48|96) ;; *) exit 2 ;; esac
export ADAPTIVE17_PAIRED_WORKERS="$3"
if [ "$1" = run ]; then test "$SLURM_CPUS_PER_TASK" = "$3"; fi
case "$2" in morph|fixed) ;; *) exit 2 ;; esac
case "$1" in check|run) ;; *) exit 2 ;; esac
A="$D"_"$2"
export LABEL_SRC="$P" PYTHONPATH="$D:$P/src:$P" TARGET_RL_CONFIG="$D/inputs/center17.yaml"
export ADAPTIVE17_PROFILE=center ADAPTIVE17_OPEN=1 ADAPTIVE17_ARM="$2"
export PAIRED_CENTER_ROOT="$A"_center PAIRED_OPEN_ROOT="$A"_open
export ADAPTIVE17_ROOT="$PAIRED_CENTER_ROOT"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT V4R_LOCAL_SIM ARS17_ROOT EARLY17_ROOT
cd "$D"
sha256sum --quiet -c adaptive.sha256
test ! -e STOP
cd "$P"
test "$(git rev-parse HEAD)" = 8a226cd23fa53c60ba52d5da9e06aae24ee915c4
test -z "$(git status --porcelain -- src configs scripts tests experiments/v4r/paired_admission_20261216 experiments/v4r/full_dagger_convergence_20261210)"
sha256sum --quiet -c "$D/adaptive17/baselines/source.sha256"
sha256sum --quiet -c "$D/adaptive17/baselines/teacher_source.sha256"
cd "$D"
if [ "$1" = check ]; then
    "$PY" -B -m unittest adaptive17.test_paired_center adaptive17.test_paired_map -v
    if [ "$2" = fixed ]; then "$PY" -B -m unittest adaptive17.test_fixed_actor -v; fi
    "$PY" -B -m adaptive17.paired_center check
    exit 0
fi
echo "CENTER $2 $(date -Is)"
"$PY" -B -m adaptive17.paired_center run
test -s "$PAIRED_CENTER_ROOT/complete.json"
test ! -e STOP
export ADAPTIVE17_ROOT="$PAIRED_OPEN_ROOT"
echo "OPEN $2 $(date -Is)"
open_run() {
    "$PY" -B -m adaptive17.curriculum "$1" "$PAIRED_CENTER_ROOT" "$PAIRED_CENTER_ROOT" open
}
if [ ! -e "$ADAPTIVE17_ROOT/panels.json" ]; then open_run check; fi
if [ ! -e "$ADAPTIVE17_ROOT/complete.json" ]; then open_run run; fi
open_run verify
test ! -e STOP
export ADAPTIVE17_ROOT="$A"_map
echo "MAP $2 $(date -Is)"
if [ ! -e "$ADAPTIVE17_ROOT/identity.json" ]; then "$PY" -B -m adaptive17.paired_map check; fi
if [ ! -e "$ADAPTIVE17_ROOT/complete.json" ]; then "$PY" -B -m adaptive17.paired_map run; fi
"$PY" -B -m adaptive17.paired_map verify
echo "VERIFIED_PAIRED_MAP $2 $(date -Is)"
