"""Post-design, failure-conditioned mechanism audit. Never used for tuning or admission."""
from pathlib import Path
import hashlib
import sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from . import pilot, fitting, evaluate, selector, shadow
from .pilot import ROOT, digest, c, file_sha256, save, BASE, check, roll, curriculum, CAP
from audit_pair48.diagnose import read

RESERVED=(58104104,58104186,58106111,58106299)


def plan(audit):
    study=c.read(ROOT/'study.json')
    fit=c.read(ROOT/'fit_labels.json')
    archive=read(audit/'audit_576.json.gz')
    blocked={g['scene'] for g in fit['groups']}
    blocked.update(q['scenario']['seed'] for q in study['development']+study['historical'])
    blocked.update(s['case']['scenario']['seed'] for r in archive['rounds'] for s in r['samples'])
    items=[]
    for r in archive['rounds'][1:]:
        failures=[t for t in r['train'] if not t['hit'][0] and t['seed'] not in blocked]
        # No alternative-policy outcomes, types of error or coordinates in ranking.
        rank=lambda t:hashlib.sha256(('held-fail-v1/'+str(t['seed'])).encode()).hexdigest()
        for t in sorted(failures,key=rank)[:2]:
            items.append(dict(role='conditional_misses',case=pilot.point(t),
                         expected=[t[k][0] for k in ('hit','G','dD_km','dV_mps')]))
    check(tuple(x['case']['scenario']['seed'] for x in items)==RESERVED,'changed controls')
    return dict(policy=c.read(ROOT/'frozen.json')['sha256'],alternate=shadow.PLAN_SHA,
                script=file_sha256(Path(__file__)),data=archive['experiment'],items=items,
                status='historical G11 failures chosen after all 16 development baselines hit; diagnostic only')


def both():
    p=fitting.frozen()
    check(file_sha256(ROOT/'shadow_plan.json')==shadow.PLAN_SHA,'shadow identity')
    q=shadow.policy_for_shadow(p,c.read(ROOT/'shadow_plan.json'))
    return dict(main=p,shadow=q)


@lru_cache(maxsize=1)
def children():
    p=c.read(ROOT/'frozen.json')
    return dict(main=p,shadow=shadow.policy_for_shadow(p,c.read(ROOT/'shadow_plan.json')))


def choices(task,policies,ref):
    observed={}
    alternatives={}
    for study,m in policies.items():
        for k in selector.METHODS:
            iv,log=selector.first(m,k,ref['decisions'])
            key=None
            if iv:
                key=digest([BASE,task,iv])
                alternatives[key]=iv
            observed[study+'_'+k]=dict(key=key,log=log)
    return dict(case=task,actors={k:v['sha256'] for k,v in policies.items()},
                ref=ref['sha256'],alternatives=alternatives,arms=observed)


def one(task,tag=None):
    folder=ROOT/'challenge'/digest(task)
    case=task['case']
    ref=pilot.simulate(folder/'ref.gz',case,None)
    pilot.validate_ref(task,ref)
    ch=choices(task,children(),ref)
    if tag is None:
        save(folder/'choices.json',ch)
        return list(ch['alternatives'])
    check(ch==c.read(folder/'choices.json'),'unbound panel')
    iv=ch['alternatives'][tag]
    z=pilot.simulate(folder/(tag+'.gz'),case,iv)
    roll.paired(ref,z,case,BASE,iv)
    return tag


def verify(task,policies):
    folder=ROOT/'challenge'/digest(task)
    case=task['case']
    ref=pilot.checked(folder/'ref.gz',case,None)
    pilot.validate_ref(task,ref)
    ch=choices(task,policies,ref)
    check(ch==c.read(folder/'choices.json'),'choice changed')
    outcomes={None:dict(row=evaluate.compact(ref),flight=ref['sha256'],intervention=None)}
    for token,iv in ch['alternatives'].items():
        z=pilot.checked(folder/(token+'.gz'),case,iv)
        diff=roll.paired(ref,z,case,BASE,iv)
        for arm,v in ch['arms'].items():
            if v['key']==token:
                group,k=arm.split('_')
                actual,log=selector.first(policies[group],k,z['decisions'])
                check(actual==iv and log==v['log'],'causal disagreement')
        outcomes[token]=dict(row=evaluate.compact(z),flight=z['sha256'],contrast=diff,intervention=iv)
    data={k:outcomes[v['key']] for k,v in ch['arms'].items()}
    data['base']=outcomes[None]
    return dict(task=task,n_flights=len(outcomes),results=data)


def run(audit,record_only):
    panel=plan(audit)
    save(ROOT/'failure_design.json',panel)
    if record_only:
        print('Recorded',digest(panel))
        return
    policies=both()
    check(policies['main']['sha256']==panel['policy'],'drift')
    with ProcessPoolExecutor(CAP,mp_context=get_context('spawn'),initializer=curriculum.init_worker) as pool:
        refs={pool.submit(one,t):t for t in panel['items']}
        jobs=[]
        for f in as_completed(refs):
            jobs.extend(pool.submit(one,refs[f],k) for k in f.result())
        for i,f in enumerate(as_completed(jobs)):
            print('verified',i+1,f.result(),flush=True)
    results=[verify(t,policies) for t in panel['items']]
    save(ROOT/'failure_results.json',dict(design=digest(panel),records=results,
                                         flights=sum(r['n_flights'] for r in results)))
    print('done', {name:sum(r['results'][name]['row']['hit'] for r in results)
                   for name in results[0]['results']},flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),'--plan' in sys.argv)
