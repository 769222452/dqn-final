#!/usr/bin/env bash
set -euo pipefail
BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
FORMAL="$BASE/deployment/conference_300s_2091_v2_20261203/formal"
python3 - "$FORMAL" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
analysis=root/'analysis'
record=json.loads((analysis/'ANALYSIS_PROVENANCE.json').read_text())
assert record['source_commit']=='eeffc415e057f94f4cce607591bb219166ef297f'
assert record['source_tree']=='b782168a617fb735b4e72897c8d582914ad15e79'
assert record['case_count']==357 and record['paired_contrast_count']==16
assert set(record['analysis_files']) == {p.name for p in analysis.iterdir() if p.is_file()}-{'ANALYSIS_PROVENANCE.json'}
for name,expected in record['analysis_files'].items():
    path=analysis/name
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.stat().st_size==expected['size'] and digest==expected['sha256'],name
report=root/'FORMAL_REPORT_ZH.md'
assert hashlib.sha256(report.read_bytes()).hexdigest()==record['report_sha256']
data=json.loads((analysis/'CLOUD_EVIDENCE.json').read_text())
assert data['expected_cases']==357 and data['recorded_cases']==357
assert data['all_case_identity_verified']
assert all(x['record_status']=='COMPLETED' and x['stop']=='SUCCESS' for x in data['cases'])
print('UPLOADED_ANALYSIS_VERIFIED',len(record['analysis_files']),record['analysis_files']['CLOUD_EVIDENCE.json']['sha256'])
PY
