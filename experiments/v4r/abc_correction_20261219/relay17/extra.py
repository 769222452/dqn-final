"""Post-hoc check for one historical case. Never used for training or the on-policy score."""
from .audit import *
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time
K=45314111
# Extend d16 (start=192, lambda=.25, duration=672) and compare with activating at t=0.
EXTRA={f'x{i:02}':dict(mode='forced',start=t,action=option(v,n))for i,(t,v,n)in enumerate([
    (192,.25,672),(192,.25,768),(192,.25,912),(192,.25,1008),
    (0,.25,1200),(0,.25,912),(192,.2,1008),(192,.3,1008)])}
EX=ROOT/'extension'
def one(name):
    p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    case=CASES[K];rule=EXTRA[name]
    f=EX/(name+'.json.gz')
    if not f.exists():
        d=run_flight(p,rule,K);validate(d,p,rule,K)
        save(f,dict(name=name,case=case,rule=rule,backbone=PARENT,protocol=file_sha256(EX/'design.json'),data=d,digest=digest(d)))
    z=load(f);d=z['data']
    check(z['digest']==digest(d)and z['case']==case and z['rule']==rule and z['backbone']==PARENT and z['protocol']==file_sha256(EX/'design.json'),'changed path')
    r=validate(d,p,rule,K)
    check(d['relay']['active']==[rule['start'],None,rule['action']],'wrong action')
    print(name,r['hit'],r['failure_category'],r['dD_km'],r['dV_mps'],r['min_margin'],r['wall_s'],flush=True)
    return row(K,name,d,load(EX/'local_base.json.gz')['data'])
if __name__=='__main__':
    src=c.source_identity(c.ROOT)
    check(src['source_clean']and src['commit']==c.PIN and digest(CASES[K])==digest(load(ROOT/'flights/base'/f'{K}.json.gz')['case']),'case')
    prm=load(ROOT/'protocol.json')
    check(prm['parent']==PARENT and c.CFG==load(cloud.OUT/'protocol.json')['cfg'],'settings')
    if not (EX/'design.json').exists():
        save(EX/'design.json',dict(version=1,split='dev post-hoc only',K=K,parent=PARENT,case=CASES[K],rules=EXTRA,
        driver={f:file_sha256(SRC/f)for f in ('extra.py','policy.py','audit.py','search.py','predictor.py')},
        physics=src,config=c.CFG,backbone_job='39772946',reason='historical unresolved 111, extend d16; retain all attempts'))
    else:
        spec=load(EX/'design.json')
        check(spec['rules']==EXTRA and spec['case']==CASES[K] and spec['config']==c.CFG and spec['parent']==PARENT,'design mismatch')
        for name,sha in spec['driver'].items():
            path=SRC/name
            if name=='extra.py' and file_sha256(path)!=sha:
                check(all((EX/(k+'.json.gz')).is_file()for k in EXTRA),'legacy files read-only')
                path=ROOT/'v1code'/name
            check(file_sha256(path)==sha,'original driver')
    if not (EX/'local_base.json.gz').exists():
        p=pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
        rule=dict(mode='base')
        d=run_flight(p,rule,K);validate(d,p,rule,K)
        save(EX/'local_base.json.gz',dict(case=CASES[K],backbone=PARENT,data=d,digest=digest(d),rule=rule))
    t=time.perf_counter()
    with ProcessPoolExecutor(4,mp_context=get_context('spawn'))as pool:
        out=list(pool.map(one,EXTRA))
    table('111追加诊断.csv',out)
    print('attempts',len(out),'seconds',time.perf_counter()-t,flush=True)
