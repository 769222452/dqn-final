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
case "$1" in check|run|review) ;; *) exit 2 ;; esac
A="$D"_"$2"
export LABEL_SRC="$P" PYTHONPATH="$D:$P/src:$P" TARGET_RL_CONFIG="$D/inputs/center17.yaml"
export ADAPTIVE17_PROFILE=center ADAPTIVE17_OPEN=1 ADAPTIVE17_ARM="$2"
export PAIRED_CENTER_ROOT="$A"_center PAIRED_OPEN_ROOT="$A"_open
export ADAPTIVE17_ROOT="$PAIRED_CENTER_ROOT"
export ADAPTIVE17_AERO="${ADAPTIVE17_AERO:-reference}"
export ADAPTIVE17_KERNEL_DIR="${D}_kernels"
export ADAPTIVE17_VERIFY_WORKERS="${ADAPTIVE17_VERIFY_WORKERS:-3}"
export ADAPTIVE17_OPEN_REVIEW="${ADAPTIVE17_OPEN_REVIEW:-full}"
case "$ADAPTIVE17_OPEN_REVIEW" in full|defer) ;; *) exit 2 ;; esac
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
case "$ADAPTIVE17_AERO" in
    reference) ;;
    checked|native)
        if [ "$1" = check ]; then
            "$PY" -B -m adaptive17.fast_aero "$ADAPTIVE17_KERNEL_DIR"
        fi ;;
    *) exit 2 ;;
esac
"$PY" -B -c 'from adaptive17 import parallel_verify as v, fast_aero as a; print("PAIRED_RUNTIME", a.identity(), v.worker_count())'
open_run() {
    "$PY" -B -m adaptive17.curriculum "$1" "$PAIRED_CENTER_ROOT" "$PAIRED_CENTER_ROOT" open
}
if [ "$1" = review ]; then
    export ADAPTIVE17_ROOT="$PAIRED_OPEN_ROOT"
    test -s "$ADAPTIVE17_ROOT/complete.json"
    open_run verify
    exit 0
fi
if [ "$1" = check ]; then
    "$PY" -B -m unittest adaptive17.test_paired_center adaptive17.test_paired_map adaptive17.test_paired_speed -v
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
if [ ! -e "$ADAPTIVE17_ROOT/panels.json" ]; then open_run check; fi
if [ ! -e "$ADAPTIVE17_ROOT/complete.json" ]; then open_run run; fi
if [ "$ADAPTIVE17_OPEN_REVIEW" = full ]; then
    open_run verify
else
    open_run inventory
fi
test ! -e STOP
export ADAPTIVE17_ROOT="$A"_map
echo "MAP $2 $(date -Is)"
if [ ! -e "$ADAPTIVE17_ROOT/identity.json" ]; then "$PY" -B -m adaptive17.paired_map check; fi
if [ ! -e "$ADAPTIVE17_ROOT/complete.json" ]; then "$PY" -B -m adaptive17.paired_map run; fi
"$PY" -B -m adaptive17.paired_map verify
echo "VERIFIED_PAIRED_MAP $2 $(date -Is)"
if [ "$ADAPTIVE17_OPEN_REVIEW" = defer ]; then echo "OPEN_REPLAY_PENDING $2"; fi
