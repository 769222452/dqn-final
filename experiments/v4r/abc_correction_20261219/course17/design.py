"""Frozen sampling and constrained search space for the first outward curriculum."""
import copy,hashlib,sys,time,json,os,io,gzip,tarfile
from pathlib import Path
from functools import lru_cache
from test17 import engine as e
from test17.engine import c,ca,pc,check,digest,load,save,np,file_sha256,cloud,PARENT
from ars17 import search as ars
from ars17.engine import PANELS as V15
from test17.run import prep as previous

ROOT=Path(os.environ['COURSE17_ROOT']).resolve()
SRC=Path(__file__).resolve().parent
BASE=SRC.parent
N=96
BANDS=['center','short','long','slow','fast']
METHODS=['ref','course','mixed']
HS=e.CORE[:3]
OLD='c2a623d933d0afdaf6629e77197099d6b4cf8d7fd5bbf557bae28bfd0b12c68a'
SHIFT=ars.SPEC
SPEC=dict(schema='course17/1',seed=17,sampling=2026122371,ordering=2026122372,directions_seed=172371,
    start=PARENT,actuator='test17 ref, lambda .25 at tier zero only; same during training and evaluation; no rescue override',
    bounds=dict(center=[2225,2275,1400,1500],short=[2212.5,2225,1400,1500],long=[2275,2287.5,1400,1500],
                slow=[2225,2275,1375,1400],fast=[2225,2275,1500,1525]),
    train='4 ordered depth quartiles; 24 new inner + 6 each side per round. Mixed same samples, same center and perturbations, shuffle side depth.',
    update='ars17 roles & update on original G; fit-only equal weights, paired perturbations, last iterate always frozen. No selection on hold or development.',
    ars={a:SHIFT[a]for a in ('rounds','directions','elite','scale','sigma','alpha','sd_floor','radius','trial_radius')},
    panels=dict(fit=[96,24,1],hold=[40,10,2],dev=[120,60,2]),history=HS,
    endpoint='1200 s; original 5 km,25 m/s + all certification and physics requirements; retain all failures',
    infer='paired target bootstrap stratified by region, dev primary; hold and three historical checks separately',
    gate='center paired 95% hit lower bound >=-2 pp, center and overall switches <=1.10x, no new physical/failed cases on hold or dev; outer hits and G both higher. No automatic deployment.',
    test_access=False,workers=N,eval_methods=METHODS,duration_s=1200,expected=6681)
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(d):return c.encode(ca.json_value(d))
def xyz(row):return (row['target']['range_km'],row['target']['speed_mps'])
def draw(zone,s,v,d):
    if zone=='center':return 2225+50*s,1400+100*v
    if zone=='short':return 2225-12.5*d,1400+100*v
    if zone=='long':return 2275+12.5*d,1400+100*v
    if zone=='slow':return 2225+50*s,1400-25*d
    if zone=='fast':return 2225+50*s,1500+25*d
    raise ValueError(zone)
def build():
    hist=list(e.C.values())+[a for g in V15.values()for a in g]+list(e.old.CASES.values())
    coords=set(map(xyz,hist));used={x['scenario']['seed']for x in hist}
    meta={};cases={};sides={z:[[]for _ in range(4)]for z in BANDS}
    for i,(split,(inner,side,replicas)) in enumerate(SPEC['panels'].items()):
        rng=np.random.default_rng([SPEC['sampling'],17,i])
        k=46170000+10000*i
        for zone in BANDS:
            n=inner if zone=='center'else side
            for j in range(n):
                s,v,u=rng.uniform(0,1,3)
                band=4*j//n
                d=(band+u)/4 if split=='fit'else u
                # Match the JSON-native target contract used by the strict terminal verifier.
                S,V=map(float,draw(zone,s,v,d))
                goal=f'c17_{split}_{zone}_{j:03}'
                check((S,V)not in coords,'target overlap')
                coords.add((S,V))
                for b in range(replicas):
                    check(k not in used,'field overlap')
                    used.add(k)
                    name=f'{goal}_{k}_0'
                    cases[k]=dict(case_id=name,target_id=goal,scenario_id=f'L2_{k}',scenario=c.asdict(c.scenario('L2',k,c.CFG)),
                        slot=0,split=split,stream=17,target=dict(name=name,range_km=S,speed_mps=V))
                    meta[k]=dict(split=split,zone=zone,goal=goal,depth=float(d)if zone!='center'else 0.,rep=b)
                    if split=='fit':sides[zone][band].append(k)
                    k+=1
    for k in HS:
        cases[k]=e.C[k];meta[k]=dict(split='regression',zone='history',goal='hist'+str(k),depth=None,rep=0)
    order={m:[list(q)for q in sides['center']]for m in METHODS[1:]}
    rng=np.random.default_rng(SPEC['ordering'])
    for z in BANDS[1:]:
        for j,chunk in enumerate(sides[z]):
            order['course'][j].extend(chunk)
            for b,k in enumerate(rng.permutation(chunk)):
                order['mixed'][(j+b)%4].append(int(k))
    gauss=np.random.default_rng(SPEC['directions_seed'])
    batches={m:[]for m in order}
    for j in range(4):
        directions=gauss.normal(size=(4,6)).tolist()
        for m in order:
            keys=order[m][j]
            check(len(keys)==len(set(keys))==48 and all(meta[k]['split']=='fit'for k in keys),'batch')
            batches[m].append(dict(number=j+1,ids=keys,weights=[1/48]*48,z=directions))
    fit=sorted(k for k in cases if meta[k]['split']=='fit')
    check(len(cases)==1075 and len(fit)==192 and all(sorted(sum(l,[]))==fit for l in order.values()),'fit partition')
    return cases,meta,batches
CASES,META,BATCH=build()
def ids(split):return [k for k in CASES if META[k]['split']==split]
def manifest():
    return dict(cases=[dict(case=CASES[k],metadata=META[k])for k in CASES],batches=BATCH)
def setup():
    for k,case in CASES.items():
        check(k not in e.C or e.C[k]==case,'conflicting case')
        e.C[k]=case
def parent():
    path=BASE/'sealed/policies/final.json'
    p=cloud.models()['final']if path.is_file()else pc.verify_policy(load(cloud.OUT/'policies/final.json'),cfg=c.CFG)
    check(p['sha256']==PARENT and p['seed']==17,'wrong parent')
    return p
def policy(p,theta,key):
    theta=np.array(theta,dtype=float)
    check(theta.shape==(6,) and np.isfinite(theta).all() and np.max(abs(theta))<=2.5,'parameter domain')
    if not np.any(theta):return p
    v=copy.deepcopy(p);off=ars.offsets(theta)
    v['correction_head'][-1]=(np.array(p['correction_head'][-1])+off).tolist()
    v['curriculum17']=dict(parent=PARENT,protocol=key,theta=theta.tolist(),delta=off.tolist())
    del v['sha256'];v['sha256']=digest(v)
    return pc.verify_policy(v,cfg=c.CFG)
def protocol():
    prev=previous()
    check(digest(prev)==OLD,'frozen environment changed')
    p=parent()
    files={a:file_sha256(SRC/a)for a in ('__init__.py','design.py','runner.py','flight.py','checks.py','inside.sh','job.sbatch','revision.txt')}
    return dict(spec=SPEC,cohorts=digest(manifest()),parent=p['sha256'],previous=prev,physics_commit=c.PIN,
                cfg=c.CFG,files=files,revision=(SRC/'revision.txt').read_text().strip())
