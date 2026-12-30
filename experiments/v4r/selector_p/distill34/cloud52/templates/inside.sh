#!/usr/bin/env bash
set -euo pipefail
umask 077
X=$(cd "$(dirname "$0")" && pwd)
D=$(cd "$X/../pairedmaps_77a8899a1394" && pwd)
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
export ADAPTIVE17_ROOT="$X/result"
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

test "$1" = run
test "$2" = morph
test "$3" = 48
test "$(cat morph.job)" = 39855444
test "$(cat DRIVER_COMMIT)" = 77a8899a139498f72ec82a7352cecb1c0e5f93ac
test "$(sha256sum adaptive.sha256 | cut -c1-64)" = 92b231d6a81570663f0ba644a8a8bbc1b91408aa709607fb4c461eae8c89a7e1
test "$(sha256sum check-morph.sha256 | cut -c1-64)" = 5ba539eeed08866e40ae387a2b3878bfde42d7940a85876fee27d87c51e00e61
sha256sum --quiet -c check-morph.sha256
grep -q '^CURRICULUM_VERIFIED 22f93b88f4f5a0ccd0d54ff3a1003f131c0ae559f91f0bd1ec5ea785036eba83 111171' slurm-39855444.out
test "$(sha256sum "$PAIRED_CENTER_ROOT/complete.json" | cut -c1-64)" = c71cdd21accc05a915bbe2cc430b6e1f5f3d75ca85504859eb9198c110a8c222
test "$(sha256sum "$PAIRED_OPEN_ROOT/complete.json" | cut -c1-64)" = 5328b99184f7f1c2e20d1e50c3538420c342a56ce4e26ee20cf98f795a8cdb9e
test ! -e "$ADAPTIVE17_ROOT/STOP"
(cd "$X" && sha256sum --quiet -c bundle.sha256)
echo "CHECKED_BASELINE $(date -Is)"
"$PY" -B "$X/compare.py"
