"""Package already-complete results. No training, prediction, or flight calls."""
from pathlib import Path
import csv, hashlib, json, shutil, subprocess, zipfile
from datetime import datetime, timezone, timedelta

REPO=Path('E:/work/target-rl-plan-20261201')
OPS=Path('E:/work/plan_operations_20261201')
ROOT=REPO/'runs/v4p_plan_20261201/F8D2000B/plan'
OUT=OPS/'delivery'
META=ROOT/'delivery'
COMMIT='5f29824ec458a17c4ecae49c4206f0724a8a7ccf'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def same_copy(a,b):
    b.parent.mkdir(parents=True,exist_ok=True)
    if b.exists():
        if sha(a)!=sha(b):raise RuntimeError('Refuse different existing file: '+str(b))
    else:shutil.copy2(a,b)

assert json.loads((ROOT/'stage_state.json').read_text())['status']=='COMPLETE'
assert json.loads((ROOT/'stage_state.json').read_text())['stage']=='report'
assert subprocess.check_output(['git','-c','safe.directory='+REPO.as_posix(),'-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==COMMIT
OUT.mkdir(exist_ok=True);META.mkdir(exist_ok=True)
same_copy(OUT/'RUN_SUMMARY_ZH.md',META/'RUN_SUMMARY_ZH.md')
for name in ['extract_trajectories.py','TRAJECTORY_POSTPROCESS.md','label_diagnostics.py','LABEL_DIAGNOSTICS.md','audit_fitted_artifacts.py','final_preflight_tests.log','pip-freeze.txt','20261201_115505_formal.stdout.log','20261201_115505_formal.stderr.log','finalize_delivery.py']:
    same_copy(OPS/name,META/'operations'/name)
same_copy(OUT/'build_run_summary.py',META/'operations/build_run_summary.py')
same_copy(OUT/'ANALYSIS_START_HERE_ZH.md',META/'ANALYSIS_START_HERE_ZH.md')

verified=list(csv.DictReader((ROOT/'report/raw_evidence_verification.csv').open(encoding='utf-8',newline='')))
assert len(verified)==2848 and all(r['summary_matches_raw']=='True' for r in verified)
inventory={}
for line in (ROOT/'report/SHA256SUMS').read_text().splitlines():
    digest,name=line.split('  ',1);inventory[name]=digest
verified_inputs=0
for name,digest in inventory.items():
    p=ROOT/name
    assert p.is_file(),name
    # Raw gzip was fully checked by the frozen report; do not repeat 24 GB I/O.
    if name.startswith('evidence/'):continue
    assert sha(p)==digest,name
    verified_inputs+=1
rep=ROOT/'report/representative'
for line in (rep/'SHA256SUMS').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert sha(rep/name)==digest,name

readme='''# 计划级可行性实验交付\n\n正式源码冻结于 `5f29824ec458a17c4ecae49c4206f0724a8a7ccf`。\n\n- 实验报告、全部2048标签、128完整决策状态、201完整冻结/外折选择器、全部闭环汇总、配对统计、图及4组预先指定轨迹均在本目录。\n- `plan_results_review_20261202.zip` 保留以上数据和运维记录，不含约23.97 GB的原始压缩执行证据。原始证据完整保留于 `E:/work/target-rl-plan-20261201/runs/v4p_plan_20261201/F8D2000B/plan/evidence/`，没有删除或替换。\n- 冻结报告逐一核验了2848条标签/部署原始证据与汇总一致，原始SHA清单在 `report/SHA256SUMS`。\n- 新增轨迹来自已有证据的后处理，没有新增飞行或重拟合；轨迹自身清单为 `report/representative/SHA256SUMS`。\n- `delivery/DELIVERY_SHA256SUMS` 覆盖审阅包全部文件（不包含该清单自身）。\n- `plan_source_5f29824.zip` 是完整冻结Git源码归档，置于运维交付目录；原仓库工作HEAD仍保持冻结提交。结果按用户后续授权上传到独立GitHub分支；冻结工作目录HEAD保持原样。\n\n本次是计划选择器可行性实验，未开展多轮强化学习。完整结论与限制见中文报告和RUN_SUMMARY。\n'''
(META/'README_DELIVERY_ZH.md').write_text(readme,encoding='utf-8')
files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.relative_to(ROOT).parts[0]!='evidence' and p.name!='DELIVERY_SHA256SUMS')
(META/'DELIVERY_SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in files),encoding='utf-8')
files.append(META/'DELIVERY_SHA256SUMS')
result_zip=OUT/'plan_results_review_20261202.zip'
if result_zip.exists():raise RuntimeError('Result archive already exists; inspect rather than overwrite')
with zipfile.ZipFile(result_zip,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:z.write(p,Path('plan')/p.relative_to(ROOT))
with zipfile.ZipFile(result_zip) as z:
    assert z.testzip() is None
    for p in files:assert hashlib.sha256(z.read('plan/'+p.relative_to(ROOT).as_posix())).hexdigest()==sha(p)
source_zip=OUT/'plan_source_5f29824.zip'
if source_zip.exists():raise RuntimeError('Source archive already exists; inspect rather than overwrite')
subprocess.run(['git','-c','safe.directory='+REPO.as_posix(),'-C',str(REPO),'archive','--format=zip','--output='+str(source_zip),COMMIT],check=True)
with zipfile.ZipFile(source_zip) as z:assert z.testzip() is None
record={'completed_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),'scientific_commit':COMMIT,'raw_summary_checks':len(verified),'rechecked_nonraw_original_files':verified_inputs,'review_file_count':len(files),'archives':{p.name:{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in [result_zip,source_zip]},'raw_evidence_retained':str(ROOT/'evidence'),'raw_included_in_review_zip':False,'no_new_flights':True}
(OUT/'DELIVERY_VERIFICATION.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in [result_zip,source_zip,OUT/'RUN_SUMMARY_ZH.md',OUT/'DELIVERY_VERIFICATION.json']),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False,indent=2))
