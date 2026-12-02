"""Package and verify completed V4Q artifacts; runs no scientific computation."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import zipfile

ROOT=Path('E:/work/target-rl-v4q-20261202')
OUT=ROOT/'runs/v4q_20261202/F8D2000B'
OPS=Path('E:/work/v4q_operations_20261202')
OLD=Path('E:/work/target-rl-plan-20261201/runs/v4p_plan_20261201/F8D2000B/plan')
DEST=Path('E:/work/v4q_delivery_20261202')
COMMIT='0e37654157dba0be1947ca7602281f1404ddfc46'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def git(*args):
    return subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'-C',str(ROOT),*args])

if git('rev-parse','HEAD').decode().strip()!=COMMIT or git('status','--porcelain').strip():
    raise RuntimeError('Frozen source commit or worktree changed')
verification=json.loads((OUT/'report/DELIVERY_VERIFICATION.json').read_text(encoding='utf-8'))
if verification['records']!=240 or verification['raw_logs_checked']!=480:
    raise RuntimeError('Final verification is incomplete')

DEST.mkdir(exist_ok=True)
source_zip=DEST/'v4q_source_0e37654.zip'
analysis_zip=DEST/'v4q_analysis_20261202.zip'
full_zip=DEST/'v4q_full_evidence_20261202.zip'
if any(p.exists() for p in [source_zip,analysis_zip,full_zip]):
    raise RuntimeError('Delivery archives already exist; do not overwrite')

tracked=[x.decode('utf-8') for x in git('ls-files','-z').split(b'\0') if x]
source_files={name:ROOT/name for name in tracked}
ops_files={p.name:p for p in OPS.iterdir() if p.is_file() and p.suffix in {'.py','.md','.json','.log'}}
result_files={p.relative_to(OUT).as_posix():p for p in OUT.rglob('*') if p.is_file() and p.suffix!='.lock' and p.name!='SHA256SUMS'}
old_files={name:OLD/name for name in ['identity.json','cases.json','plan_labels.jsonl','report/closed_loop_flights.csv']}
old_files.update({p.relative_to(OLD).as_posix():p for p in (OLD/'store/states').glob('*/state.json')})

# Scan exact package candidates without emitting secret content. Archives only
# contain tracked source or explicitly named scientific/operation artifacts.
patterns=[rb'gh[pousr]_[A-Za-z0-9]{30,}',rb'github_pat_[A-Za-z0-9_]{50,}',
          rb'AKIA[0-9A-Z]{16}',rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
          rb'https://[^\s/@:]+:[^\s/@]+@']
scanned=0
for p in set(source_files.values())|set(ops_files.values())|set(result_files.values())|set(old_files.values()):
    if p.suffix.lower() in {'.json','.jsonl','.yaml','.yml','.py','.md','.txt','.log','.sh','.ps1','.csv','.toml','.cfg'}:
        data=p.read_bytes();scanned+=1
        if any(re.search(pattern,data) for pattern in patterns):
            raise RuntimeError('Potential credential pattern in package candidate: '+str(p))

hashes={name:sha(p) for name,p in result_files.items()}
(OUT/'SHA256SUMS').write_text(''.join(f'{h}  {name}\n' for name,h in sorted(hashes.items())),encoding='utf-8')
result_files['SHA256SUMS']=OUT/'SHA256SUMS'

def archive(path, files, metadata, extras=None):
    extras=extras or {}
    checks={name:sha(p) for name,p in files.items()}
    for name,data in extras.items():checks[name]=hashlib.sha256(data).hexdigest()
    manifest=json.dumps(metadata,ensure_ascii=False,indent=2).encode('utf-8')
    extras=dict(extras,BUNDLE_MANIFEST_json=manifest)
    extras['BUNDLE_MANIFEST.json']=extras.pop('BUNDLE_MANIFEST_json')
    checks['BUNDLE_MANIFEST.json']=hashlib.sha256(manifest).hexdigest()
    sums=''.join(f'{h}  {name}\n' for name,h in sorted(checks.items())).encode('utf-8')
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for name,p in sorted(files.items()):
            z.write(p,name,compress_type=zipfile.ZIP_STORED if p.suffix.lower() in {'.gz','.zip','.npz','.png','.pdf'} else zipfile.ZIP_DEFLATED)
        for name,data in extras.items():z.writestr(name,data)
        z.writestr('CONTENTS_SHA256SUMS',sums)
    with zipfile.ZipFile(path) as z:
        if len(z.namelist())!=len(checks)+1 or len(set(z.namelist()))!=len(z.namelist()):
            raise RuntimeError('Archive duplicate/count mismatch')
        for name,expected in checks.items():
            h=hashlib.sha256()
            with z.open(name) as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            if h.hexdigest()!=expected:raise RuntimeError('Archive SHA mismatch: '+name)
    digest=sha(path)
    (path.with_suffix('.zip.sha256')).write_text(f'{digest}  {path.name}\n',encoding='utf-8')
    result=dict(path=str(path),bytes=path.stat().st_size,sha256=digest,verified_files=len(checks),zip_sha_and_all_entries_verified=True)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result

patch=git('diff','--binary','5f29824ec458a17c4ecae49c4206f0724a8a7ccf',COMMIT)
git_record=git('show','-1','--format=fuller','--stat',COMMIT)
source=archive(source_zip,source_files,dict(kind='complete_tracked_source_working_bytes',commit=COMMIT,
    tracked_files=len(tracked),preserves_recorded_working_tree_line_endings=True),
    {'V4Q_SOURCE_CHANGE.patch':patch,'V4Q_GIT_RECORD.txt':git_record})

common={'source/'+source_zip.name:source_zip}
common.update({'operations/'+name:p for name,p in ops_files.items()})
common.update({'historical_reference/'+name:p for name,p in old_files.items()})
compact_results={name:p for name,p in result_files.items() if not name.endswith('certification.jsonl.gz')}
excluded=[name for name in result_files if name not in compact_results]
readme='''V4Q-1—V4Q-3 已完成。先看 results/report/INTERPRETATION_ZH.md。
analysis 包保留全部 240 个单任务结果、逐步控制/名义预测日志、CSV、图、协议和完整源码，
以及引用的旧计划标签与完整状态；仅省略大体积逐积分认证日志 certification.jsonl.gz。
full_evidence 包包括这些认证原始日志。SOURCE ZIP 保留运行时实际源码换行字节。
每个包的 CONTENTS_SHA256SUMS 覆盖包内文件；所有条目已逐个回读校验。
旧数据为引用证据，不计入 240 个新任务。未训练网络，未按新结果调整控制器。
operations 中 review_results.py/final_analysis.py 为事后分析，不属于冻结科学入口。
重新运行请先读源码 experiments/v4q_20261202/README.md，用 --old 指向 historical_reference，
设置原配置环境变量；已有产物的续跑身份检查不会因移机而被擅自绕过。
'''.encode('utf-8')
base=dict(source_commit=COMMIT,identity=verification['identity'],new_tasks=240,full_1200s=228,
          success_instances=20,physical_violations=3,certification_rejections=9,network_training=False)
analysis=archive(analysis_zip,dict(common,**{'results/'+name:p for name,p in compact_results.items()}),
    dict(base,kind='analysis_with_complete_controller_logs',excluded_raw_certification_files=excluded),{'READ_ME_ZH.txt':readme})
full=archive(full_zip,dict(common,**{'results/'+name:p for name,p in result_files.items()}),
    dict(base,kind='complete_scientific_evidence',excluded_raw_certification_files=[]),{'READ_ME_ZH.txt':readme})
summary=dict(source=source,analysis=analysis,full=full,credential_pattern_scan_files=scanned,
             raw_certification_logs_in_full=sum(name.endswith('certification.jsonl.gz') for name in result_files),
             status='VERIFIED',new_flights_during_packaging=0,github_uploaded=False)
(DEST/'DELIVERY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('DELIVERY VERIFIED',flush=True)
