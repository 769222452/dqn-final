"""Local offline evidence bundle. No upload and no remote access."""
from analyse import *
from zipfile import ZipFile,ZIP_DEFLATED
import re
ROOT=Path(os.environ['LABEL_SRC'])
def collect():
    assert sys.flags.optimize==0
    groups={};add=lambda name,p:groups.__setitem__(name,p)
    for p in HERE.glob('*.py'):
        if p.name not in ('audit48.py','direct_report.py'):add(p.name,p)
    for p in HOME.iterdir():
        if p.suffix in {'.md','.csv','.log','.json','.png','.pdf','.npz'}:add(p.name,p)
    for sub in ('accepted_replay','paired'):
        for p in (HOME/sub).rglob('*'):
            if p.is_file() and p.suffix in {'.json','.jsonl','.gz'}:add(p.relative_to(HOME).as_posix(),p)
    assert len(list(P.rglob('*.json.gz')))==402
    assert len(list((HOME/'accepted_replay').rglob('*.json.gz')))==6
    for f in ['stopped_39759874.csv','stopped_39759874.json','verify_stopped_39759874.py','core17x_84d6ff5_20261222_stopped_39759874.tgz','core17x_84d6ff5_20261222.tgz']:
        add(f,REF/f)
    old=REF/'verified_39752422'
    files=list(read(old/'done.json')['files'])+['done.json']+list(read(old/'receipts.json'))
    for q in read(old/'receipts.json'):
        files.extend(((Path(q).parent/f).as_posix() for f in ['flights.jsonl','binding.json']))
    for f in files+['grow/morph/policy_v02.json','grow/morph/policy_v03.json','wide/morph/policy_v01.json','wide/morph/task_draw_00.json']:
        add('verified_39752422/'+f,old/f)
    for f in ['data/surrogate_v4c/controller.json','data/surrogate_v4c/controller.npz','data/geometry_f8d2000b/manifest.json',
              'data/geometry_f8d2000b/generator_candidates.json','data/lookahead_v4c/AB_metrics.json','data/lookahead_v4c/manifest.json',
              'runs/v4c/F8D2000B/surrogate/fit.log','runs/v4c/F8D2000B/surrogate/labels.jsonl','runs/v4c/F8D2000B/surrogate/contexts.summary.json',
              'configs/runtime_v4r_morph_no_lookahead.json','src/certified_flight/surrogate.py','src/certified_flight/environment.py','src/certified_flight/aero.py',
              'scripts/v4c_collect_contexts.py','experiments/v4r/mbrl_policy_20261208/PROTOCOL.md']:
        add('source_reference/'+f,ROOT/f)
    return groups
def checked(b,name):
    bad=rb'(?:-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY|(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{27,}|(?:https?|ssh)://[^\s/]+:[^\s/]+@|(?:[Pp]assword|[Aa]ccess[_-]?[Tt]oken)\s*=\s*["\x27][^"\x27\s]{6,}["\x27])'
    assert not re.search(bad,b),name
def main():
    files=collect()
    assert all(f in files for f in ['内层控制对照报告.md','普通任务计时.md','代理模型覆盖核查.md','备用求解与耗时核查.md','takeover_replay.csv','README_ZH.md'])
    dest=REF/'V4R_inner_39759874.zip'
    records={}
    for name,p in sorted(files.items()):
        by=p.read_bytes()
        checked(by,name)
        if name.endswith('json.gz'):checked(gzip.decompress(by),name)
        if name.endswith('.tgz'):
            with tarfile.open(p) as f:
                for m in f:
                    if m.isfile():
                        b=f.extractfile(m).read()
                        checked(gzip.decompress(b) if m.name.endswith('.gz') else b,m.name)
        records[name]=sha(by)
    stamp=''.join(f'{v}  {k}\n' for k,v in records.items()).encode()
    if dest.exists():
        with ZipFile(dest) as z:
            if z.read('SHA256SUMS')!=stamp:dest=dest.with_name(dest.stem+'_'+sha(stamp)[:8]+'.zip')
    if not dest.exists():
        tmp=dest.with_suffix('.'+str(os.getpid())+'.tmp')
        with ZipFile(tmp,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
            for name in records:z.write(files[name],name)
            z.writestr('SHA256SUMS',stamp)
        with ZipFile(tmp) as z:
            assert z.testzip() is None and len(z.namelist())==len(records)+1
            for n,h in records.items():assert sha(z.read(n))==h
        tmp.rename(dest)
    with ZipFile(dest) as z:
        assert z.read('SHA256SUMS')==stamp
        for n,h in records.items():assert sha(z.read(n))==h
    print(dest,len(records),dest.stat().st_size,sha(dest.read_bytes()))
if __name__=='__main__':main()
