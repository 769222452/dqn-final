#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
mkdir -p "$BASE/incoming/conference_300s_2091_v2_20261203" \
         "$BASE/deployment/conference_300s_2091_v2_20261203"
test -f "$BASE/deployment/rootless_exec_v2.sh"
test -L "$BASE/repo/.venv/bin/python"
printf 'CONFERENCE_DIRECTORIES_READY\n'
