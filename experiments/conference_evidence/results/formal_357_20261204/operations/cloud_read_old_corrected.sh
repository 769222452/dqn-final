BASE=/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203
FILE="$BASE/deployment/conference_300s_2091_20261203/pilot-job-39282876/analysis_corrected_eeffc41/CLOUD_EVIDENCE.json"
python3 - "$FILE" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
print('expected',r['expected_cases'],'recorded',r['recorded_cases'],'identity',r['all_case_identity_verified'])
for x in r['cases']:
 print(x['case_id'],x['record_status'],x['fixed_identity_status'],x['geometry_changes_recorded'],x['error_message'])
 print('windows',[(z['start_s'],z['end_s'],z['range_increment_km'],z['end']['status']) for z in x['windows']])
for z in r['contrast_summary']:
 print('contrast',z['contrast'],z['start_s'],z['end_s'],z['n_valid'],z['n_expected'],z['available_pair_mean_km'])
PY
