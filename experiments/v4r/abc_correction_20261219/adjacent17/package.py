"""Package the independent experiment with the parent model and record checksums."""
from .advantage import frozen
from .common import *
from .coverage import PRE, HISTORY
import hashlib,zipfile,re,subprocess,platform
def package():
    sha=frozen()[0]
    check(read(OUT/"decision.json")['frozen']==sha,"wrong final model")
    for name,n in (("hold_head",40),("hold_v15",40),("train",120),("hold_policy",40),("dev_policy",120)):
        check(len(list((OUT/name).glob("*.json.gz")))==n,f"incomplete {name}")
    for item in ('实验报告.md','修正与优势.pdf','修正与优势.png','learnability.json','group_audit.json',
                 'order_sensitivity.json','任务027轨迹差.pdf','controller_replay.json','head_result.json','opportunities.json',
                 'hold_result.json','dev_result.json','frozen_policy.json','warm_trust_offline.json','validation_checks.txt'):
        check((OUT/item).stat().st_size>0,item)
    check("OK" in (OUT/"validation_checks.txt").read_text(encoding='utf8'),"validation failed")
    for p in OUT.glob('*.err'):
        check(p.stat().st_size==0,'Inspect '+p.name)
    check("OK" in (OUT/"tests.txt").read_text(encoding='utf8'),"missing tests")
    dest=OUT/"center17_adjacency.zip"
    check(not dest.exists(),'do not overwrite a bundle')
    check(not subprocess.check_output(['git','status','--porcelain','--','adjacent17'],cwd=c.BASE),"Uncommitted experiment code")
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.BASE,text=True).strip()
    files={p.relative_to(OUT).as_posix():p for p in OUT.rglob("*")if p.is_file() and p.suffix in
           {'.py','.md','.csv','.json','.pdf','.png','.txt','.gz','.log','.err'} and p.name not in ('preview.png','trace_preview.png','SHA256SUMS.txt')}
    for p in HERE.iterdir():
        if p.suffix in {".py",".md"}:
            files["adjacent17/"+p.name]=p
    for name,p in [('parent_identity',RUN/'identity.json'),('cohorts',RUN/'cohorts.json'),
                   ('policy_v14',RUN/ARM/'policy_v14.json'),('policy_v15',RUN/ARM/'policy_v15.json')]:
        files[f'history/{name}.json']=p
    for name,expected in HISTORY.items():
        check(file_sha256(PRE/name)==expected,'source history changed')
        files['history/'+name]=PRE/name
    files['history/center17.yaml']=c.BASE/'inputs/center17.yaml'
    files['history/dev_v15.jsonl']=RUN/ARM/'development_v15'/'flights.jsonl'
    summary=dict(commit=rev,archive=META["id"],model=sha,protocol=read(OUT/"protocol.json"),includes_physics=False,
                 python=platform.python_version(),numpy=np.__version__,platform=platform.system(),driver_base="6103932f206915c100d8801f19efa53eaf5f4e28")
    files['manifest.json']=OUT/'manifest.json'
    save(OUT/'manifest.json',summary)
    keys=sorted(files)
    def allowed(b,key):
        if key.endswith(('.pdf','.png')):return
        if key.endswith('.gz'):b=gzip.decompress(b)
        if key.endswith(('.json','.json.gz')):json.loads(b)
        for pat in (rb"gh[pousr]_[0-9a-zA-Z]{30,}",rb"github_pa[t]_[a-zA-Z0-9_]{20,}",
                    rb"-----BEGIN [A-Z ]*PRIVATE [K]EY-----",rb"https?://[^/\s]+:[^/\s]+@",
                    rb"(?i)(?:passw[o]rd|api[_-]?k[e]y|access_tok[e]n|auth[o]rization|secr[e]t)\"?\s*[:=]\s*[\"']?[a-zA-Z0-9+/_-]{6,}"):
            check(not re.search(pat,b),'Review before sharing '+key)
    checks=[]
    for key in keys:
        f=files[key]
        allowed(f.read_bytes(),key)
        checks.append(file_sha256(f)+'  '+key)
    manifest=OUT/'SHA256SUMS.txt'
    manifest.write_bytes(('\n'.join(checks)+'\n').encode('utf8'))
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=5)as z:
        for key in keys:z.write(files[key],key)
        z.write(manifest,manifest.name)
    with zipfile.ZipFile(dest)as z:
        check(z.testzip() is None and len(z.namelist())==len(keys)+1,'archive corruption')
        for line in z.read(manifest.name).decode().splitlines():
            dg,key=line.split("  ",1)
            check(hashlib.sha256(z.read(key)).hexdigest()==dg,'checksum '+key)
    h=file_sha256(dest)
    (OUT/(dest.name+'.sha256')).write_text(h+'  '+dest.name+'\n',encoding='utf8')
    print(len(keys)+1,h,dest.stat().st_size,rev)
if __name__=="__main__":package()
