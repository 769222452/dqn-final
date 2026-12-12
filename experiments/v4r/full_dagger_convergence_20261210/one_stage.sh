#!/usr/bin/env bash
set -euo pipefail
HERE=experiments/v4r/full_dagger_convergence_20261210
: "${V4R_SRC:?set V4R_SRC}" "${V4R_OPS:?set V4R_OPS}" "${V4R_PY:?set V4R_PY}"
: "${V4R_ROOTLESS_EXEC:?set V4R_ROOTLESS_EXEC}" "${V4R_EXPECTED_COMMIT:?set V4R_EXPECTED_COMMIT}"
fail() { printf 'V4R deployment refused: %s\n' "$*" >&2; exit 1; }
for path in "$V4R_SRC" "$V4R_OPS" "$V4R_PY" "$V4R_ROOTLESS_EXEC"; do
  [[ "$path" = /* && "$path" != *$'\n'* ]] || fail 'absolute paths required'
done
SRC=$(cd -- "$V4R_SRC" && pwd -P)
OPS=$(cd -- "$V4R_OPS" && pwd -P)
PY="$V4R_PY"
[[ "$OPS" != / && ! -L "$V4R_OPS" && "$OPS/" != "$SRC/"* && "$SRC/" != "$OPS/"* ]] ||
  fail 'source and operations directories must be separate'
cd "$SRC"
[[ "$0" -ef "$SRC/$HERE/one_stage.sh" && "$(git rev-parse --show-prefix)" = '' ]] ||
  fail 'entry point or Git root differs from V4R_SRC'
check_source() {
  local commit status
  commit=$(git rev-parse --verify HEAD)
  status=$(git status --porcelain --untracked-files=normal)
  [[ "$commit" =~ ^[0-9a-f]{40}$ && "$commit" = "$V4R_EXPECTED_COMMIT" && -z "$status" ]] ||
    fail 'checkout is dirty or HEAD differs from V4R_EXPECTED_COMMIT'
}
check_source
# Install complete records without overwriting an earlier deployment or test manifest.
publish() {
  local dest="$1" temp
  temp=$(mktemp "$OPS/.record.XXXXXXXX")
  printf '%s\n' "$2" > "$temp"
  ln -- "$temp" "$dest"
  rm -- "$temp"
}
deployment=$(
  printf '%s\n' 'v4r-dagger-deployment/2' "$SRC" "$OPS" "$PY" "$V4R_EXPECTED_COMMIT"
  sha256sum "$V4R_ROOTLESS_EXEC" "$HERE/one_stage.sh" "$HERE/cloud_job.sbatch"
)
if [[ -e "$OPS/deployment.identity" ]]; then
  [[ -f "$OPS/deployment.identity" && ! -L "$OPS/deployment.identity" &&
     "$(cat "$OPS/deployment.identity")" = "$deployment" ]] || fail 'deployment identity changed'
else
  # The initial allocation may already have its own scheduler stdout/stderr.
  shopt -s nullglob dotglob
  for existing in "$OPS"/*; do
    [[ -n "${SLURM_JOB_ID:-}" && ! -L "$existing" && -f "$existing" &&
       ( "$existing" = "$OPS/slurm-$SLURM_JOB_ID.out" || "$existing" = "$OPS/slurm-$SLURM_JOB_ID.err" ) ]] ||
      fail 'use a new empty V4R_OPS directory'
  done
  shopt -u nullglob dotglob
  publish "$OPS/deployment.identity" "$deployment"
fi
[[ ! -L "$OPS/results" && ! -L "$OPS/tests_passed.json" && ! -e "$OPS/tests_passed.txt" ]] ||
  fail 'redirected or legacy deployment output'
if [[ "${1:-}" = --bind ]]; then exit 0; fi
[[ $# -eq 0 && -x "$PY" ]] || fail 'invalid stage arguments or interpreter'
mkdir "$OPS/.stage.lock" || fail 'concurrent or interrupted stage, inspect the deployment'
trap 'rmdir "$OPS/.stage.lock"' EXIT
export TARGET_RL_CONFIG=configs/v4r_decision_restart_s23.yaml
export PYTHONPATH="$SRC/src" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CERTIFIED_FLIGHT_REQUIRE_COMPILED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CF_RUNTIME TARGET_RL_LIBRARY AOA_OBJECTIVE AOA_SURROGATE AOA_SAFETY_VARIANT
tests=(
  tests/test_v4r_full_dagger_convergence.py tests/test_v4r_full_dagger_groups.py
  tests/test_v4r_full_dagger_overlap.py tests/test_v4r_policy_control.py
  tests/test_v4r_learned_drag_driver.py tests/test_v4r_learned_drag.py tests/test_plan_identity.py
  tests/test_v4r_generation_records.py tests/test_v4r_dagger_audit.py
  tests/test_learned_drag_evidence.py tests/test_learned_drag_review_identity.py
)
test_identity() {
  "$PY" -B - "$HERE" "$OPS/deployment.identity" "${tests[@]}" <<'PY'
import hashlib, importlib.metadata, json, os, sys
from pathlib import Path

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

here = Path(sys.argv[1])
protocol = json.loads((here/'protocol.json').read_text(encoding='utf-8'))
paths = [here/name for name in ('protocol.json', 'review_v2.json', 'PROTOCOL.md')]
paths += [Path(os.environ['TARGET_RL_CONFIG']), Path(protocol['teacher_model']),
          Path('pytest.ini'), Path('tests/conftest.py'), *map(Path, sys.argv[3:])]
packages = sorted((d.metadata['Name'], d.version, hashlib.sha256(
    (d.read_text('RECORD') or '').encode()).hexdigest()) for d in importlib.metadata.distributions())
print(json.dumps(dict(schema='v4r-dagger-pytest/2', commit=os.environ['V4R_EXPECTED_COMMIT'],
                      deployment_sha256=digest(sys.argv[2]), python=sys.version,
                      executable=sys.executable, python_sha256=digest(sys.executable),
                      dependencies=packages, tests=sys.argv[3:],
                      files={p.as_posix(): digest(p) for p in paths}), sort_keys=True))
PY
}
signature=$(test_identity)
[[ -n "$signature" ]] || fail 'empty test identity'
if [[ -f "$OPS/tests_passed.json" ]]; then
  [[ "$(cat "$OPS/tests_passed.json")" = "$signature" ]] ||
    fail 'interpreter, dependencies, protocol or tests changed, use a fresh deployment'
else
  [[ ! -e "$OPS/results" ]] || fail 'existing results without bound test evidence'
  "$PY" -B -m pytest -q "${tests[@]}"
  check_source
  [[ "$(test_identity)" = "$signature" ]] || fail 'test identity changed during pytest'
  publish "$OPS/tests_passed.json" "$signature"
fi
"$PY" -B "$HERE/driver.py" --step --out "$OPS/results"
