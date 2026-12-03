#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
PKG="$BASE/incoming/conference_300s_2091_v2_20261203"
SRC="$PKG/source"
PY="$BASE/repo/.venv/bin/python"
ROOTLESS="$BASE/deployment/rootless_exec_v2.sh"
test -d "$OPS" && test -d "$PKG" && test -L "$PY"
test -f "$ROOTLESS"
test ! -e "$SRC"
run_python() { bash "$ROOTLESS" "$PY" -B "$@"; }
run_python "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
    --archive "$PKG/conference_source.tar.gz" --plan "$PKG/conference_pilot_plan.json"
TMP=$(mktemp -d "$PKG/source.tmp.XXXXXXXX")
tar -xzf "$PKG/conference_source.tar.gz" -C "$TMP"
run_python "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
    --archive "$PKG/conference_source.tar.gz" --plan "$PKG/conference_pilot_plan.json" --source "$TMP"
mv -- "$TMP" "$SRC"
run_python "$SRC/experiments/conference_evidence/prepare_runtime.py" \
    > "$OPS/asset_verification.json"
run_python "$SRC/experiments/conference_evidence/run_experiment.py" plan --kind pilot \
    --out "$OPS/regenerated_pilot_plan.json"
run_python - "$PKG/conference_pilot_plan.json" "$OPS/regenerated_pilot_plan.json" <<'PY'
import json,sys
from pathlib import Path
assert json.loads(Path(sys.argv[1]).read_text()) == json.loads(Path(sys.argv[2]).read_text())
print('PLAN_MATCH')
PY
date -Is > "$OPS/prepared_at.txt"
printf 'PREPARED_SOURCE=%s\n' "$SRC"
