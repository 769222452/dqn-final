"""Build a portable evidence bundle; large original flight simulator and its licensed inputs stay external."""
import zipfile,subprocess,json
from .recheck import *
from .offline_check import verify,sha
from ars17.archive import scan
def git(*args):
    return subprocess.check_output(['git',*args],cwd=SRC).decode().strip()
def archive():
    files={}
    check(not git('status','--porcelain','--','.'),'uncommitted run or analysis source')
    def add(name,p):
        check(name not in files and '..'not in name and not name.startswith('/')and p.is_file() and not p.is_symlink(),'conflict')
        files[name]=p
    for f in ROOT.rglob('*'):
        if f.is_file():add('output/'+f.relative_to(ROOT).as_posix(),f)
    for f in SRC.iterdir():
        if f.suffix in ('.py','.sh','.sbatch','.md'):add('p0s17/'+f.name,f)
    for f in (SRC.parent/'ars17').glob('*.py'):add('ars17/'+f.name,f)
    for f in (SRC.parent/'app').glob('*.py'):add('app/'+f.name,f)
    for name in ('center17.py','inputs/center17.yaml'):add(name,SRC.parent/name)
    for name in ('smoke.log','smoke.err','tests.txt'):add('checks/'+name,ROOT.parent/name)
    for f in (ROOT.parent/'smoke1/checks').glob('*.json.gz'):add('checks/'+f.name,f)
    for name in ('protocol.json','cohorts.json','search_design.json','platform.json','policies/v15.json','policies/final.json','frozen.json','eval_design.json'):
        add('reference/'+name,cloud.OUT/name)
    for m,ks in [('v15',ids('dev')),('final',list(CASES))]:
        for k in ks:
            name='flights/'+m+f'/{k}.json.gz'
            add('reference/'+name,cloud.OUT/name)
    check(len([f for f in files if f.startswith('output/flights/')])==2803,'count')
    index={}
    for n,p in sorted(files.items()):
        b=p.read_bytes()
        if p.suffix not in ('.pdf','.png'):scan(n,b)
        index[n]=sha(b)
    manifest=dict(files=index,job=JOB,protocol=meta(),commit=git('rev-parse','HEAD'),
                  experiment=load(ROOT/'protocol.json')['run_source'],physics=c.PIN,seed=17,
                  instructions='Read output/review/训练与验收.md and output/review/配对复核.md. Run python p0s17/offline_check.py PATH_TO_ZIP. Re-simulation requires the pinned full simulator and runtime.')
    dest=ROOT.parent/'Center17_P0_seed17_39772766_verified.zip'
    if not dest.exists():
        with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=5)as z:
            for n,p in sorted(files.items()):
                z.write(p,n,compress_type=zipfile.ZIP_STORED if n.endswith(('.gz','.png'))else zipfile.ZIP_DEFLATED)
            z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2))
    with zipfile.ZipFile(dest)as z:check(json.loads(z.read('manifest.json'))==manifest,'existing archive differs')
    verify(dest)
    h=file_sha256(dest)
    c.atom(ROOT.parent/(dest.name+'.sha256'),(h+'  '+dest.name+'\n').encode())
    print(dest.name,h,dest.stat().st_size)
if __name__=='__main__':archive()
