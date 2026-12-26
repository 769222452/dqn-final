#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")/.." && pwd)
H=$(cd "$D/../.." && pwd)
P=$H/deployment/l2_region_20261216/source
if [ "${2:-}" = pilot48 ]; then P=$H/deployment/pair48_cert_8a226cd; fi
PY=$H/repo/.venv/bin/python
export LABEL_SRC="$P" PYTHONPATH="$D:$P/src:$P" TARGET_RL_CONFIG="$D/inputs/center17.yaml"
export ADAPTIVE17_ROOT="${D}_results"
profile=${2:-wide}
unset ADAPTIVE17_OPEN ADAPTIVE17_PILOT48
case "$profile" in
 wide) export ADAPTIVE17_PROFILE=wide ;;
 sequential) export ADAPTIVE17_PROFILE=center ADAPTIVE17_ROOT="${D}_sequential" ;;
 curriculum) export ADAPTIVE17_PROFILE=center ADAPTIVE17_ROOT="${D}_curriculum" ;;
 coverage) export ADAPTIVE17_PROFILE=center ADAPTIVE17_ROOT="${D}_coverage" ;;
 hybrid) export ADAPTIVE17_PROFILE=center ADAPTIVE17_ROOT="${D}_hybrid" ;;
 open) export ADAPTIVE17_PROFILE=center ADAPTIVE17_ROOT="${D}_open" ;;
 pilot48) export ADAPTIVE17_PROFILE=center ADAPTIVE17_ROOT="${D}_pilot48"; profile=open ;;
 center|full|refine|checkpoint) export ADAPTIVE17_PROFILE=center ;;
 *) exit 2 ;;
esac
case "$1" in check|run|verify) ;; *) exit 2;; esac
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT V4R_LOCAL_SIM
cd "$D"
sha256sum --quiet -c adaptive.sha256
test ! -e STOP
cd "$P"
test "$(git rev-parse HEAD)" = 8a226cd23fa53c60ba52d5da9e06aae24ee915c4
test -z "$(git status --porcelain -- src configs scripts tests experiments/v4r/paired_admission_20261216 experiments/v4r/full_dagger_convergence_20261210)"
sha256sum --quiet -c "$D/adaptive17/baselines/source.sha256"
sha256sum --quiet -c "$D/adaptive17/baselines/teacher_source.sha256"
cd "$D"
if [ "$profile" = curriculum ] || [ "$profile" = coverage ] || [ "$profile" = hybrid ] || [ "$profile" = open ]; then
 test "$#" = 2
 parent="$H/deployment/adaptive17_center_6e69cf7f2e71_results"
 sequential="$H/deployment/adaptive17_seq_34dab15bdbce_b_sequential"
 if [ "$1" = check ]; then
   ADAPTIVE17_PROFILE=wide "$PY" -B -m unittest adaptive17.test_admission adaptive17.test_learn -v
   "$PY" -B -m unittest adaptive17.test_center adaptive17.test_sequential -v
   "$PY" -B -m unittest discover -s adaptive17 -t . -p 'test_curriculum*.py' -v
 fi
 if [ "$profile" = open ]; then
   export ADAPTIVE17_OPEN=1
   if [ "$1" = check ]; then
     "$PY" -B -m unittest discover -s adaptive17 -t . -p 'test_open*.py' -v
     "$PY" -B -m unittest adaptive17.test_trajectory -v
     "$PY" -B -m unittest adaptive17.test_return_backtrack adaptive17.test_return_modes adaptive17.test_curriculum_return_actor \
       adaptive17.test_curriculum_return_batch adaptive17.test_curriculum_return_learning \
       adaptive17.test_curriculum_return_lineage adaptive17.test_curriculum_return_rollout -v
   fi
 fi
 if [ "$2" = pilot48 ]; then
   export ADAPTIVE17_PILOT48=1
   profile=pilot48
 fi
 "$PY" -B -m adaptive17.curriculum "$1" "$parent" "$sequential" "$profile"
 if [ "$1" = run ]; then "$PY" -B -m adaptive17.curriculum verify "$parent" "$sequential" "$profile"; fi
 exit 0
fi
if [ "$profile" = sequential ]; then
 test "$#" = 2
 parent="$H/deployment/adaptive17_center_6e69cf7f2e71_results"
 if [ "$1" = check ]; then
   ADAPTIVE17_PROFILE=wide "$PY" -B -m unittest adaptive17.test_admission adaptive17.test_learn -v
   "$PY" -B -m unittest adaptive17.test_center -v
   "$PY" -B -m unittest discover -s adaptive17 -t . -p 'test_sequential*.py' -v
 fi
 "$PY" -B -m adaptive17.sequential "$1" "$parent"
 if [ "$1" = run ]; then "$PY" -B -m adaptive17.sequential verify "$parent"; fi
 exit 0
fi
if [ "$1" = check ]; then
 ADAPTIVE17_PROFILE=wide "$PY" -B -m unittest discover -s adaptive17 -t . -p 'test_*.py' -v
 if [ "$ADAPTIVE17_PROFILE" = center ]; then
   "$PY" -B -m unittest adaptive17.test_center adaptive17.test_runner.Checks.test_full_schedule_synthetic -v
   "$PY" -B -m unittest discover -s adaptive17 -t . -p 'test_refine*.py' -v
 fi
fi
if [ "$profile" != refine ] && [ "$profile" != checkpoint ]; then
 if [ "$profile" = full ] && [ "$1" = run ] && [ -s "$ADAPTIVE17_ROOT/complete.json" ]; then
   "$PY" -B -m adaptive17.run verify
 else
   "$PY" -B -m adaptive17.run "$1"
   if [ "$1" = run ]; then "$PY" -B -m adaptive17.run verify; fi
 fi
fi
if [ "$profile" = full ] || [ "$profile" = refine ] || [ "$profile" = checkpoint ]; then
 parent="$ADAPTIVE17_ROOT"
 extra=()
 if [ "$profile" = refine ] || [ "$profile" = checkpoint ]; then
   parent=${3:?missing center result directory}
   expected=${4:?missing center experiment ID}
   if [ "$profile" = checkpoint ]; then
     test "$#" = 5
     extra=("${5:?missing frozen SHA-256}")
   fi
 else
   if [ "$1" = check ]; then exit 0; fi
   expected=$("$PY" -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' "$parent/identity.json")
 fi
 export ADAPTIVE17_ROOT="${D}_refined"
 if [ "$profile" = full ] && [ "$1" = run ]; then
   "$PY" -B -m adaptive17.refine check "$parent" "$expected"
 fi
 "$PY" -B -m adaptive17.refine "$1" "$parent" "$expected" "${extra[@]}"
 if [ "$1" = run ]; then "$PY" -B -m adaptive17.refine verify "$parent" "$expected" "${extra[@]}"; fi
fi
