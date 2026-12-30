"""Small, isolated, identity-bound experiments above retained P. One simulator per worker."""
import os,sys,hashlib,gzip,json,math,shutil,lzma,io,csv,time,platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from multiprocessing import get_context
from functools import lru_cache
from collections import Counter
for envkey in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[envkey]='1'
D=Path(__file__).resolve().parent
B=D.parent
V=B/'value33'
WORK=B.parents[3]
ARCH=WORK/'curriculum_ops/paired_open_maps_20261226/matched48'
VAULT=Path(os.environ.get('P34_DATA',r'C:/Users/LENOVO/.codex/visualizations/2026/12/12/01a268b7-8407-7bb2-a574-1e8a981252ea/P34_research'))
sys.path.insert(0,str(B))
import retained as lock
from retained import check,sha
import numpy as np
def enc(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def digest(x):
    return sha(enc(x))
def read(p):
    return json.loads(Path(p).read_bytes())
def unzip(p):
    return json.loads(gzip.decompress(p.read_bytes()))
def check_space():
    for p,min_mb in ((VAULT,620),(D,210)):
        check(shutil.disk_usage(p).free>min_mb*2**20,'low space on '+str(p.drive))
    check(not (D/'STOP').exists() and not (VAULT/'STOP').exists(),'stop requested')
def atom(p,b):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        check(p.read_bytes()==b,'existing evidence differs '+str(p))
        return
    w=p.with_name(p.name+'.'+str(os.getpid())+'.part')
    w.write_bytes(b)
    w.replace(p)
def save(p,x):
    atom(p,enc(x))
def table(p,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    atom(p,f.getvalue().encode('utf-8-sig'))
def readt(p):
    with open(p,encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def buildid():
    p=lock.verify_profile()
    cfg=read(B/'design.json')
    paths=[B/'retained.py',D/'bench.py',ARCH/'teach29/backend.py',ARCH/'teach29/common.py']
    return dict(p=lock.LOCK,model=p['model'],open=p['opening'],rule=p['default'],cfg=p['cfg'],
        physical=p['physics'],driver=p['driver'],teacher=cfg['teacher'],
        backend=read(ARCH/'teach29/paired17/design.json')['backend'],
        files={w.name:sha(w.read_bytes()) for w in paths},python=platform.python_version(),numpy=np.__version__)
@lru_cache(maxsize=1)
def runtime():
    v,m,native,backend=lock.runtime()
    check(v.D['teacher']==v.c.teacher_model()['sha256'] and v.H==lock.verify_profile()['model'],'frozen model drift')
    check(v.D['cfg']==v.f.digest(v.c.CFG) and v.f.MORPH and v.f.PAIRED,'flight mode')
    return v,m,native,backend
def row(u):
    r=u['data']['row']
    for k in ('G','dD_km','dV_mps','min_margin','t_end'):
        check(math.isfinite(r[k]),'invalid value: '+k)
    check(r['hit']==(r['reason']=='END' and r['t_end']==1200 and abs(r['dD_km'])<=5 and abs(r['dV_mps'])<=25),'hit drift')
    check(r['level']=='L2','wrong level')
    return dict(hit=int(r['hit']),G=r['G'],d=r['dD_km'],v=r['dV_mps'],time=r['t_end'],
                violation=int(r['physical_violation']),reason=r['failure_category'],margin=r['min_margin'],switch=r['n_switches'])
def check_map(v,m,n,u):
    n.assert_clean()
    m.check_map(u['data'],'six',v.c.CFG['actions'])
    row(u)
def ref(x,tag,cached=None):
    v,m,n,backend=runtime()
    check(tag in ('I','T'),'ref role')
    case=v.case_of(x)
    if cached is None:
        with m.interface(v,'P'):u=v.simulate(case,tag,None)
    else:u=cached
    r=v.verify(u,x,tag,None)
    check_map(v,m,n,u)
    check(r['case_id']==x['task'] and r['controller']['morph'],'task')
    ctrl=r['controller']
    if tag=='T':
        check(ctrl['teacher_sha256']==v.D['teacher'] and 'policy_sha256' not in ctrl,'full teacher')
    else:
        check(ctrl['policy_sha256']==v.H and not u['labels'] and 'teacher_sha256' not in ctrl,'student')
    return u
def normalized(x):
    s=str(x['seed'])
    check(s.isdecimal() and x['split']=='fit' and x['task']=='cv17_fit_'+s+'_0','require fit')
    a,b=float(x['target_range_km']),float(x['target_speed_mps'])
    tile='x%dy%d'%(math.floor((a-2187.5)/12.5),math.floor((b-1325)/25))
    check(tile==x['tile'],'wrong tile')
    return dict(seed=s,task=x['task'],split='fit',target_range_km=a,target_speed_mps=b,tile=tile)
def vault_file(uid,key):
    check(len(uid)==64 and key.replace('_','').isalnum(),'invalid file key')
    return VAULT/uid[:20]/(key+'.xz')
def unpack(uid,key,expected):
    b=vault_file(uid,key).read_bytes()
    check(sha(b)==expected,'receipt mismatch '+key)
    obj=json.loads(lzma.decompress(b))
    check(obj['stamp']['uid']==uid and obj['stamp']['key']==key,'record identity')
    return obj['body']
def record(uid,key,x,method,make,validate,extra=None):
    check_space()
    p=vault_file(uid,key)
    stamp=dict(uid=uid,key=key,case=runtime()[0].case_of(x),method=method,extra=extra)
    if p.exists():
        b=p.read_bytes()
        item=json.loads(lzma.decompress(b))
        check(item['stamp']==stamp,'cache mismatch')
        u=item['body']
        validate(u)
    else:
        u=make()
        b=lzma.compress(enc(dict(stamp=stamp,body=u)),preset=2)
        atom(p,b)
    return dict(key=key,sha=sha(b),size=len(b),seed=x['seed'],method=method,tile=x['tile'],**row(u))
def lockset(name,plan):
    check(name.replace('_','').isalnum(),'run name')
    root=D/'runs'/name
    save(root/'plan.json',plan)
    return root,digest(plan)
def verified(name,raw=False):
    root=D/'runs'/name
    plan=read(root/'plan.json')
    meta=read(root/'seal.json')
    results=read(root/'records.json')
    check(meta['uid']==digest(plan) and digest(results)==meta['records'] and len(results)==meta['n'],'seal')
    if raw:
        for k,r in results.items():
            check(k==r['key'] and sha(vault_file(meta['uid'],k).read_bytes())==r['sha'],'evidence '+k)
    return meta['uid'],results
def pool_run(name,plan,fn,jobs,workers=5):
    check(workers in range(1,6) and len(jobs)>0,'budget')
    root,uid=lockset(name,plan)
    start=time.monotonic()
    print('START',name,uid,len(jobs),workers,flush=True)
    if (root/'seal.json').exists():
        check(len(verified(name,True)[1])==len(jobs),'existing run size')
        print('already complete')
        return
    idx=iter(jobs)
    pending=set()
    results={}
    log=root/'progress.jsonl'
    with ProcessPoolExecutor(workers,mp_context=get_context('spawn')) as pool:
        try:
            for _ in range(min(len(jobs),workers*2)):
                pending.add(pool.submit(fn,uid,*next(idx)))
            while pending:
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                for fut in done:
                    r=fut.result()
                    k=r['key']
                    check(k not in results,'duplicate job')
                    results[k]=r
                    with log.open('ab') as fp:
                        fp.write(enc(dict(n=len(results),stamp=time.time(),**r))+b'\n')
                    if len(results)==1 or len(results)%10==0 or len(results)==len(jobs):
                        print('DONE',len(results),len(jobs),round(time.monotonic()-start,1),k,flush=True)
                    check_space()
                    j=next(idx,None)
                    if j is not None:pending.add(pool.submit(fn,uid,*j))
        except BaseException:
            for fut in pending:fut.cancel()
            raise
    check(len(results)==len(jobs),'incomplete pool')
    for k,r in results.items():
        check(sha(vault_file(uid,k).read_bytes())==r['sha'],'stored file changed')
    save(root/'records.json',results)
    save(root/'seal.json',dict(uid=uid,n=len(results),records=digest(results)))
    print('SEALED',name,len(results),sum(r['size'] for r in results.values()),flush=True)
