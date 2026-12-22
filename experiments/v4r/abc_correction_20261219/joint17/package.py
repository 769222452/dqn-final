"""Archive research artifacts plus frozen controllers; no credential/configuration directories."""
from .protocol import *
from .panels import PANEL
from .evaluate import release
from adjacent17.common import RUN,ARM
import gzip,hashlib,zipfile,re,subprocess,platform

def package():
    OUT=ROOT
    check(read(ROOT/"release.json")==release(),"release changed")
    for name,n in [('parents',120),('tails',3367),('resolved',120),('replays',2),('duration',200),('replication',120),('secondary',120)]+[
                (p+name,n) for p in ('','control_','consensus_')for name,n in [('hold',40),('dev',120)]]:
        check(len(list((ROOT/name).glob('*.json' if name=='resolved' else '*.json.gz')))==n,name)
    for item in ('实验报告.md','实验报告.html','timing_coverage.pdf','timing_coverage.png','authority.png','authority.pdf',
                 'paired.png','paired.pdf','pair_audit.json','timing_summary.json','authority.json','duration_report.json',
                 'oof_diagnostic.json','candidate.json','summary_dev.csv','summary_hold.csv','summary.json','protocol.json',
                 'secondary_report.json','secondary_pairs.csv','secondary_design.json','replication_report.json','replication_design.json','replication_pairs.csv','control_design.json','consensus_design_v2.json','duration_design_v2.json','release.json','joint_checks.txt'):
        check((ROOT/item).stat().st_size>0,item)
    check('PASS primary and diagnostic comparator, 320 paired records' in
          (ROOT/'joint_checks.txt').read_text(encoding='utf-8'),'complete flight audit missing')
    for item in ('unit.txt','extra_checks.txt','verification.txt'):
        check((ROOT/item).read_text(encoding='utf-8').strip().endswith('OK'),'unit tests failed')
    for p in OUT.glob('*.err'):
        check(p.stat().st_size==0,'Inspect '+p.name)
    dest=OUT/'center17_joint17.zip'
    check(not dest.exists(),'do not overwrite a bundle')
    check(not subprocess.check_output(['git','status','--porcelain','--','joint17'],cwd=c.BASE),'Uncommitted experiment')
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.BASE,text=True).strip()
    files={p.relative_to(OUT).as_posix():p for p in OUT.rglob('*')if p.is_file() and p.suffix in
           {'.md','.html','.csv','.json','.pdf','.png','.txt','.gz','.log','.err'} and p.name not in
           ('preview.png','paired_preview.png','timing_preview.png','SHA256SUMS.txt','manifest.json')}
    for folder in ('joint17','adjacent17'):
        for p in (c.BASE/folder).iterdir():
            if p.suffix in ('.py','.md'):files[folder+'/'+p.name]=p
    for p in [c.BASE/'center17.py',c.BASE/'app/center_actors.py',c.BASE/'inputs/center17.yaml']:
        files[p.relative_to(c.BASE).as_posix()]=p
    for name in ('identity','cohorts','summary'):
        files[f'history/{name}.json']=RUN/(name+'.json')
    for i in range(11,16):files[f'history/policy_v{i}.json']=RUN/ARM/f'policy_v{i}.json'
    for name in ('SHA256SUMS.txt','protocol.json','frozen_policy.json','实验报告.md','order_sensitivity.json',
                 '修正与优势.png','任务027轨迹差.png','dev_result.json','hold_result.json','head_result.json','warm_trust_offline.json'):
        files['prior/'+name]=PREV/name
    for k in keys('hold'):files[f'prior/hold_v15/{k}.json.gz']=PREV/'hold_v15'/f'{k}.json.gz'
    for k in keys('fit'):files[f'prior/train/{k}.json.gz']=PREV/'train'/f'{k}.json.gz'
    files['history/dev_v15.jsonl']=RUN/ARM/'development_v15'/'flights.jsonl'
    for name in ('长期未命中12例.csv','退步8例.csv','诊断报告.md','跨档指令对照.png','构型档位与任务误差.png'):
        files['history/'+name]=PANEL/name
    summary=dict(commit=rev,archive=META['id'],model=read(ROOT/'candidate.json')['sha256'],
                 includes_physics=False,protocol=read(ROOT/'protocol.json'),pilot_commit='069652a634d816cac00c07127b1aae85cf1963b7',
                 python=platform.python_version(),numpy=np.__version__,platform=platform.system(),driver_base=BASE,
                 final_test=False,promotion=release()['promotion'],physics=c.PIN,
                 requirements='Original compiled physics, identities, and center17/gen5/gen15 archives needed to rerun.')
    files['manifest.json']=OUT/'manifest.json'
    save(OUT/'manifest.json',summary)
    resource_keys=sorted(files)
    def allowed(b,key):
        if key.endswith(('.pdf','.png')):return
        if key.endswith('.gz'):b=gzip.decompress(b)
        if key.endswith(('.json','.json.gz')):json.loads(b)
        for pat in (rb"gh[pousr]_[0-9a-zA-Z]{30,}",rb"github_pa[t]_[a-zA-Z0-9_]{20,}",
                    rb"-----BEGIN [A-Z ]*PRIVATE [K]EY-----",rb"https?://[^/\s]+:[^/\s]+@",
                    rb"(?i)(?:passw[o]rd|api[_-]?k[e]y|access_tok[e]n|auth[o]rization|secr[e]t)\"?\s*[:=]\s*[\"']?[a-zA-Z0-9+/_-]{6,}"):
            check(not re.search(pat,b),'Review before sharing '+key)
    checks=[]
    for key in resource_keys:
        f=files[key]
        allowed(f.read_bytes(),key)
        checks.append(file_sha256(f)+'  '+key)
    manifest=OUT/'SHA256SUMS.txt'
    manifest.write_bytes(('\n'.join(checks)+'\n').encode('utf8'))
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=5)as z:
        for key in resource_keys:z.write(files[key],key)
        z.write(manifest,manifest.name)
    with zipfile.ZipFile(dest)as z:
        check(z.testzip() is None and len(z.namelist())==len(resource_keys)+1,'archive corruption')
        for line in z.read(manifest.name).decode().splitlines():
            dg,key=line.split("  ",1)
            check(hashlib.sha256(z.read(key)).hexdigest()==dg,'checksum '+key)
    h=file_sha256(dest)
    (OUT/(dest.name+'.sha256')).write_text(h+'  '+dest.name+'\n',encoding='utf8')
    print(len(resource_keys)+1,h,dest.stat().st_size,rev)
if __name__=="__main__":package()
