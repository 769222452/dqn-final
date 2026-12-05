/usr/bin/python3 -B - <<'PY'
import json,subprocess
from pathlib import Path
base=Path('/publicfs05/fs05-t6/home/t6s012851/v4r_cloud_20261203')
out=base/'incoming/conference_300s_g42_20261205/source/runs/conference_300s_g42_20261205'
for args in (['squeue','-h','-j','39315331','-o','%T|%C|%N'],['sacct','-X','-j','39315331','--format=JobIDRaw,State,ExitCode,Elapsed,AllocCPUS,End','-Pn']):
    try:print(json.dumps({'command':args,'output':subprocess.check_output(args,timeout=30).decode()}))
    except Exception as e:print(json.dumps({'command':args,'read_error':str(e)}))
g=json.loads((out/'GENERALIZATION.json').read_text())
print('GENERALIZATION_SUMMARY '+json.dumps({k:v for k,v in g.items() if k!='cases'}))
print('PHYSICAL_VIOLATION_RECORDS '+str(sum(c.get('physical_violation_records',0) for c in g['cases'])))
print('FIXED_GEOMETRY_VERIFIED '+str(all(c.get('fixed_geometry_verified') for c in g['cases'] if c['mode']=='fixed')))
for name in ('PIPELINE.json','report/REPORT_ZH.md','report/training_summary.csv'):
    p=out/name
    print('\nFILE '+name+'\n'+(p.read_text() if p.exists() else 'MISSING'))
print('REPORT_FILES '+json.dumps([{'name':p.name,'bytes':p.stat().st_size} for p in (out/'report').iterdir()]))
PY
