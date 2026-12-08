#!/usr/bin/env bash
# Preregistered MBRL loop and independent paired test; see PROTOCOL.md.
# Every output directory is created exclusively; a rerun of any step is a protocol breach.
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/mbrl_policy_20261208"
SRC="$BASE/incoming/source_mbrl_policy_20261208"
HERE=experiments/v4r/mbrl_policy_20261208
PY="$BASE/repo/.venv/bin/python"
cd "$SRC"
( set -o noclobber; date -Is > "$OPS/started" )
printf '%s\n' "$$" > "$OPS/driver.pid"
exec >> "$OPS/run.log" 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$SRC/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
git diff --exit-code HEAD --
test "$(git rev-parse HEAD)" = "$(cat "$OPS/expected_commit")"
( cd "$HERE" && sha256sum -c MODEL.sha256 )
W=44
MODEL="$HERE/nn_drag_model.json"

child=0
forward_term() { [[ "$child" -gt 0 ]] && kill -TERM "$child" 2>/dev/null || true; }
trap forward_term TERM INT
run() { "$@" & child=$!; wait "$child"; rc=$?; child=0; return $rc; }

date -Is; echo "R0 collect (teacher flies, labels every cycle)"
run "$PY" -B scripts/v4r_learned_drag.py collect \
    --seeds 66400 66655 --model "$MODEL" --certifier-q-margin 0.05 --out "$OPS/r0" --workers "$W"
date -Is; echo "train policy v1 (R0)"
run "$PY" -B scripts/v4r_learned_drag.py train-policy \
    --data "$OPS/r0" --model "$MODEL" --certifier-q-margin 0.05 --out "$OPS/policy_v1.json"

date -Is; echo "R1 collect (v1 flies, planner relabels)"
run "$PY" -B scripts/v4r_learned_drag.py collect \
    --seeds 66656 66911 --model "$MODEL" --policy "$OPS/policy_v1.json" \
    --certifier-q-margin 0.05 --out "$OPS/r1" --workers "$W"
date -Is; echo "train policy v2 (R0+R1)"
run "$PY" -B scripts/v4r_learned_drag.py train-policy \
    --data "$OPS/r0" "$OPS/r1" --model "$MODEL" --certifier-q-margin 0.05 --out "$OPS/policy_v2.json"

date -Is; echo "R2 collect (v2 flies, planner relabels)"
run "$PY" -B scripts/v4r_learned_drag.py collect \
    --seeds 66912 67167 --model "$MODEL" --policy "$OPS/policy_v2.json" \
    --certifier-q-margin 0.05 --out "$OPS/r2" --workers "$W"
date -Is; echo "train policy v3 (R0+R1+R2)"
run "$PY" -B scripts/v4r_learned_drag.py train-policy \
    --data "$OPS/r0" "$OPS/r1" "$OPS/r2" --model "$MODEL" --certifier-q-margin 0.05 --out "$OPS/policy_v3.json"

date -Is; echo "dev evaluation and pre-registered selection (68000..68015)"
run "$PY" -B scripts/v4r_learned_drag.py evaluate \
    --seeds 68000 68015 --model mbrl_v1="$OPS/policy_v1.json" --model mbrl_v2="$OPS/policy_v2.json" \
    --model mbrl_v3="$OPS/policy_v3.json" --out "$OPS/dev_eval" --workers "$W"
run "$PY" -B "$HERE/select_policy.py" "$OPS/dev_eval" "$OPS/selected.json" "$OPS/selected_path.txt" \
    "$OPS/policy_v1.json" "$OPS/policy_v2.json" "$OPS/policy_v3.json"

date -Is; echo "independent paired test (72000..72255, strong PC vs selected policy)"
run "$PY" -B scripts/v4r_learned_drag.py evaluate \
    --seeds 72000 72255 --model mbrl_policy="$(cat "$OPS/selected_path.txt")" \
    --selection "$OPS/selected.json" --out "$OPS/evaluation" --workers "$W" --evidence
date -Is; echo "RUN_CLOUD_DONE"
