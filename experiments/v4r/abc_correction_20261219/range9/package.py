"""Assemble checked trajectories without credentials, user environment or SSH tooling."""
from .explain import *
from .verify_archive import verify,sha
from ars17.archive import scan
import subprocess,zipfile
def git(*args):
    return subprocess.check_output(['git',*args],cwd=SRC).decode().strip()
def package():
    check(not git('status','--porcelain','--','.'),'commit diagnostic code first')
    f={}
    def put(k,p):
        check(p.is_file() and not p.is_symlink() and k not in f and '..' not in k and not k.startswith('/'),'file conflict')
        f[k]=p
    for k in ('raw','review','precheck'):
        for p in (ROOT/k).rglob('*'):
            if p.is_file():put(p.relative_to(ROOT).as_posix(),p)
    for k in ('protocol.json','precheck.log','precheck.err'):put(k,ROOT/k)
    for p in SRC.iterdir():
        if p.suffix in ('.py','.sh','.sbatch'):put('range9/'+p.name,p)
    for p in (SRC.parent/'ars17').glob('*.py'):put('ars17/'+p.name,p)
    for k in ('inputs/center17.yaml','center17.py','app/center_actors.py'):put(k,SRC.parent/k)
    for k in ('dev_pairs.csv','dev_report.json','protocol.json','cohorts.json','frozen.json','policies/final.json','policies/v15.json'):
        put('reference/'+k,R/k)
    for role in ('final','v15'):
        for p in (R/'flights'/role).glob('*.json.gz'):put('reference/'+p.relative_to(R).as_posix(),p)
    for i in range(1,5):
        source=R/'training'/f'round{i:02}.json'
        put('reference/training/'+source.name,source)
        d=load(source)
        for j,g in enumerate(d['batch']['groups']):
            if g!='miss_short_gt10':continue
            k=d['batch']['ids'][j]
            for m,v in d['scores'].items():
                p=R/'training/flights'/m/f'{k}.json.gz'
                r=load(p)
                check(file_sha256(p)==v['files'][j] and r['case']==CASES[k] and r['data']['row']['G']==v['case_G'][j],'trial mismatch')
                put('reference/'+p.relative_to(R).as_posix(),p)
    for sub,rr in [('center17',[1]),('gen5',range(2,6)),('gen15',range(6,16))]:
        base=OPS/sub/'verified'
        for k in ('cohorts.json','identity.json'):put('history/'+sub+'/'+k,base/k)
        for i in rr:
            for arm in ('morph','fixed'):
                put('history/'+arm+f'/v{i:02}.jsonl',base/arm/f'development_v{i:02}/flights.jsonl')
    oldpath=OPS/'diagnosis_39763533'
    for k in HARD:put(f'history/teacher/{k}.json.gz',oldpath/'teacher'/f'{k}.json.gz')
    for k,m in [(45314008,'ramp3'),(45314070,'hold_83'),(45314010,'pulse_96_1'),(45314119,'late1152')]:
        p=next(oldpath.rglob(f'{k}_{m}.json.gz'))
        put('history/interventions/'+p.name,p)
    hashes={}
    for k,p in sorted(f.items()):
        b=p.read_bytes()
        if p.suffix not in ('.pdf','.png'):scan(k,b)
        hashes[k]=sha(b)
    info=dict(files=hashes,code=git('rev-parse','HEAD'),source=load(RAW/'meta.json')['revision'],job='39772245',
              guide='Open review/诊断报告.html. With Python 3, use range9/verify_archive.py on the zip to check hashes and paired endpoints. Re-simulation requires external Center17 runtime, pinned source, and physics assets.')
    dest=ROOT/'Center17_range9_39772245.zip'
    if not dest.exists():
        with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=5)as z:
            for k,p in sorted(f.items()):
                z.write(p,k,compress_type=zipfile.ZIP_STORED if k.endswith(('.gz','.png'))else zipfile.ZIP_DEFLATED)
            z.writestr('manifest.json',json.dumps(info,sort_keys=True,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(dest)as z:check(json.loads(z.read('manifest.json'))==info,'existing archive differs')
    verify(dest)
    h=file_sha256(dest)
    c.atom(ROOT/(dest.name+'.sha256'),(h+'  '+dest.name+'\n').encode())
    print(dest.name,h,dest.stat().st_size)
if __name__=='__main__':package()