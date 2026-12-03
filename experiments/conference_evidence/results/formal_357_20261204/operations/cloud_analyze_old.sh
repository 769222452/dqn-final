set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
SRC="$BASE/incoming/conference_300s_2091_v2_20261203/source"
OLD="$BASE/deployment/conference_300s_2091_20261203/pilot-job-39282876"
PLAN="$BASE/incoming/conference_300s_2091_v2_20261203/conference_pilot_plan.json"
test ! -e "$OLD/analysis_corrected_eeffc41"
bash "$BASE/deployment/rootless_exec_v2.sh" "$BASE/repo/.venv/bin/python" -B \
    "$SRC/experiments/conference_evidence/cloud_results.py" \
    --plan "$PLAN" --runs "$OLD/results" --out "$OLD/analysis_corrected_eeffc41"
