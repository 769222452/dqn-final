#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_delta2089_20261204"
PKG="$BASE/incoming/conference_300s_delta2089_20261204"
SRC="$PKG/source"
PY="$BASE/repo/.venv/bin/python"
ROOTLESS="$BASE/deployment/rootless_exec_v2.sh"
test -f "$ROOTLESS"
test -L "$PY" || test -x "$PY"
test -d "$OPS" && test -d "$PKG"
run_python() { bash "$ROOTLESS" "$PY" -B "$@"; }
run_python "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
  --archive "$PKG/conference_300s_delta2089_source.tar.gz"
if test -e "$SRC"; then
  run_python "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
    --archive "$PKG/conference_300s_delta2089_source.tar.gz" --source "$SRC"
else
  TMP=$(mktemp -d "$PKG/source.tmp.XXXXXXXX")
  tar -xzf "$PKG/conference_300s_delta2089_source.tar.gz" -C "$TMP"
  run_python "$OPS/verify_package.py" --manifest "$PKG/source_manifest.json" \
    --archive "$PKG/conference_300s_delta2089_source.tar.gz" --source "$TMP"
  mv -- "$TMP" "$SRC"
fi
mkdir -p "$OPS/run"
date -Is > "$OPS/prepared_at.txt"
printf 'PREPARED_SOURCE=%s\n' "$SRC"
