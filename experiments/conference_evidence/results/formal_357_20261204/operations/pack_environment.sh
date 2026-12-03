#!/usr/bin/env bash
set -e
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
FORMAL="$BASE/deployment/conference_300s_2091_v2_20261203/formal"
date -Is
du -sh "$FORMAL/results/full"
find "$FORMAL/results/full" -type f | wc -l
for name in python3.11 python3.10 python3.9 python3.8 python3; do
  if command -v "$name" >/dev/null 2>&1; then command -v "$name"; "$name" --version; fi
done
if type module >/dev/null 2>&1; then module avail python 2>&1 | tail -n 20; fi
