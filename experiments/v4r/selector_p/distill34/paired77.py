"""Small local bridge test for archived cases on which the two checks change an actual plan.
Outcomes on undeployed hypothetical post-change histories are never reused.
"""
from results76 import *
import check78,deploy78,student34,safety63,timed39,population
from collections import defaultdict

BRIDGE=STORE/'bridge77'
@lru_cache(1)
def build():
    f=pulse76.verify_parent(read(D/'freeze/confirm.json'))
    j=timed39.actor(f)
    return j,deploy78.actor(j,f,deploy78.config())
def job(a,x,stamp):
    j,k=build();fn=j if a=='J' else k
    s=x['seed']
    f=BRIDGE/(s+'_'+a+'.xz')
    if f.exists():
        data=json.loads(lzma.decompress(f.read_bytes()))
        check(data['stamp']==stamp and data['x']==x and data['arm']==a,'bridge cache')
        u=student34.validate(x,fn,data['u'])
    else:
        u=student34.fly(x,fn)
        atom(f,lzma.compress(enc(dict(stamp=stamp,x=x,arm=a,u=u)),preset=2))
    return s,a,dict(sha=sha(f.read_bytes()),**safety63.evidence(u))

def run():
    known={}
    for g in ('confirm','focus_confirm','archive'):
        cases={x['seed']:x for x in population.cases(g)}
        records=readt(ROOT/'impact/guard77'/(g+'.csv'))
        check(len(cases)==len(records) and {r['seed']for r in records}==set(cases),'case scope')
        for r in records:
            if r['step']=='':continue
            s=r['seed']
            check(s not in known,'collision')
            known[s]=(g,r,cases[s])
    check(len(known)==19,'inconsistent replay count')
    stamp=dict(study='bridge77',cfg=deploy78.config(),parent=pulse76.FROZEN,build=buildid(),
        files={n:sha((D/(n+'.py')).read_bytes())for n in ('paired77','deploy78','feedback77','terminal77','replay77','pulse76')})
    save(BRIDGE/'manifest.json',dict(stamp=stamp,cases=list(known.values())))
    results=defaultdict(dict)
    with ProcessPoolExecutor(3,mp_context=get_context('spawn'))as pool:
        jobs=[pool.submit(job,a,x,stamp)for g,r,x in known.values()for a in ('J','K')]
        for i,p in enumerate(jobs):
            s,a,z=p.result()
            results[s][a]=z
            if i%2:print(i+1,s,results[s]['J']['hit'],z['hit'],z['violation'],flush=True)
    reports=[]
    for s,arms in results.items():
        g,r,x=known[s]
        check(set(arms)=={'J','K'},'incomplete')
        data=[]
        for a in ('J','K'):
            buf=(BRIDGE/(s+'_'+a+'.xz')).read_bytes()
            check(sha(buf)==arms[a]['sha'],'simulation')
            data.append(json.loads(lzma.decompress(buf))['u'])
        j,k=arms['J'],arms['K']
        check(j['hit']==int(r['original_hit'])and j['violation']==int(r['violation'])and
              all(abs(j[f]-float(r[f]))<1e-6 for f in ('d','v','time')),'platform mismatch')
        diff=student34.first_change(*data)
        check(diff['plan_s']==int(r['step'])*48,'timing drift')
        reports.append(dict(group=g,seed=s,**diff,**{a+'_'+f:y for a,z in arms.items() for f,y in z.items()}))
    table(ROOT/'impact/guard77/local_bridge.csv',reports)
    save(ROOT/'impact/guard77/bridge.json',dict(protocol=digest(stamp),
        evidence=digest(reports),tested=len(reports),platform='Windows',
        note='Only changed plans, archived cases. Parent compared against historical Linux records to 1e-6.'))
if __name__=='__main__':run()
