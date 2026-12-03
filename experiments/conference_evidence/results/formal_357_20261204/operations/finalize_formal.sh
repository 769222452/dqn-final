#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
OPS="$BASE/deployment/conference_300s_2091_v2_20261203"
PKG="$BASE/incoming/conference_300s_2091_v2_20261203"
PY="$BASE/repo/.venv/bin/python"
ROOTLESS="$BASE/deployment/rootless_exec_v2.sh"
DELIVERY="$OPS/delivery-formal-357"
test ! -e "$DELIVERY"
test -f "$OPS/formal/analysis/CLOUD_EVIDENCE.json"
df -h "$OPS" > "$OPS/delivery_disk_before.txt"
bash "$ROOTLESS" "$PY" -B "$OPS/finalize_formal.py" \
  --ops "$OPS" --incoming "$PKG" --out "$DELIVERY"
printf 'DELIVERY_PATH=%s\n' "$DELIVERY"
