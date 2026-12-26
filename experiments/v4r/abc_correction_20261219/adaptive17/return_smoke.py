"""Standalone paired integration check. Never called by the campaign runner."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
import gzip
import json
import sys

from . import flights, return_batch as batch, return_actor, return_learning, curriculum_source as source
from .contract import c, pc, ROOT, check, digest, save, file_sha256
from .curriculum import OPEN, init_worker

# Diagnostic L2 seeds and goals live outside every campaign manifest.
TRIALS = ((55924101, 2308., 1564., 0), (55924102, 2191., 1566., 9))
if OPEN:
    # Independent of all training and panel seeds, including the old smoke test.
    TRIALS = ((58924101, 2203., 1537., 0), (58924102, 2181., 1580., 2),
              (58924103, 2196., 1550., 13))  # Include the first late joint decision.


def joint_probe(index):
    return OPEN and index >= batch.SPEC['periods']['late'][0]


def _store_flight(name, data):
    payload = gzip.compress(c.encode(data), mtime=0)
    c.atom(ROOT/name, payload)
    return c.sha(payload)


def _probe(case, h, j):
    d = flights.simulate(case,h,c.LABEL)
    flights.check_flight(d,case,h,c.LABEL)
    k = case['case_id']
    sha = _store_flight(k+'.json.gz', d)
    if j>=len(d['plans']):
        return dict(case=case, index=j, status='unreached', outcome=d['row']['failure_category']), sha
    prev = d['plans'][j-1][1] if j else None
    return dict(case=case,index=j,group='diagnostic',trials=list(
        batch.proposals(j,prev,d['plans'][j][1],joint_probe(j))),joint=joint_probe(j)), sha


def run(model):
    check(ROOT.name.endswith('_return_smoke') and not ROOT.exists(),'need a new *_return_smoke folder')
    h = flights.publish_model(c.read(model))
    check(h==source.MODEL,'use the selected g11 actor')
    cases = []
    for seed,d,v,j in TRIALS:
        name=f'return_smoke_{seed}_0'
        cases.append((dict(case_id=name, target_id=name, scenario_id=f'L2_{seed}',
                      scenario=c.asdict(c.scenario('L2',seed,c.CFG)),slot=0,split='fit',stream=17,
                      target=dict(name=name,range_km=d,speed_mps=v)),j))
    spec = dict(actor=h,probe=TRIALS,config=digest(c.CFG),seed=c.SEED,
                sources={f.name:file_sha256(f) for f in Path(__file__).parent.glob('*.py')},
                protocol=batch.SPEC,update=return_actor.SPEC)
    key=digest(spec)
    save(ROOT/'diagnostic.json',spec)
    init_worker()
    with ProcessPoolExecutor(4 if OPEN else 3,mp_context=get_context('spawn'),initializer=init_worker) as pool:
        futures=[pool.submit(_probe,case,h,j) for case,j in cases]
        attempts, probe_files = [], {}
        for future in futures:
            p, sha = future.result()
            attempts.append(p)
            probe_files[p['case']['case_id']+'.json.gz'] = sha
        save(ROOT/'attempts.json',attempts)
        selected=[p for p in attempts if 'trials' in p]
        jobs={}
        fit=[]
        for i,p in enumerate(selected):
            case=p['case']
            name = case['case_id']+'.json.gz'
            payload = (ROOT/name).read_bytes()
            check(c.sha(payload) == probe_files[name], 'changed probe before fitting')
            data=json.loads(gzip.decompress(payload),object_pairs_hook=flights._unique_keys)
            fit.append(dict(case=case,student=data,generation=0,split='fit'))
            jobs[f'{i:02d}_ref']=(case,None)
            for a,t in enumerate(p['trials']):
                if t['skipped'] is None:
                    jobs[f'{i:02d}_{a}']=(case,dict(index=p['index'],action=t['action']))
        files=batch._dispatch(ROOT/'raw',pool,key,jobs,h,False)
    result=batch._reduce(ROOT/'raw',key,selected,fit,h)
    save(ROOT/'advantages.json',result)
    policy=flights.model(h)
    probe=deepcopy(policy)
    updates={}
    for head in ('plan','correction'):
        initial=head=='plan'
        mu,sd=pc.feature_scale(policy,initial=initial)
        pairs=[x for x in result['examples'] if (x['index']==0)==initial]
        weights,updates[head]=return_actor.improve(head,policy[head+'_head'],mu,sd,pairs)
        updates[head]['fit_probes']=return_learning.effect(
            head,policy[head+'_head'],weights,mu,sd,fit,0)
        probe[head+'_head']=weights
    # Diagnostic only, no DAgger retraining, no deployment or adoption.
    probe['fit_identity'].update(pooled_diagnostic=True,diagnostic_probe=key,
                                 diagnostic_parent=h,diagnostic_batch=digest(result))
    probe.pop('sha256')
    probe['sha256']=digest(probe)
    ph=flights.publish_model(probe)
    replay=[]
    for p,comparison in zip(selected,result['pairs'],strict=True):
        case=p['case']
        new=flights.simulate(case,ph,c.NET)
        row=flights.check_flight(new,case,ph,c.NET)
        name = case['case_id']+'_after.json.gz'
        probe_files[name] = _store_flight(name, new)
        before=comparison['reference']
        replay.append(dict(case=case['case_id'],g_before=before['G'],g_after=row['G'],
                           hit_before=before['hit'],hit_after=row['hit'],
                           outcome=row['failure_category']))
    summary=dict(key=key,diagnostic_only=True,attempts=len(attempts),reached=len(selected),
                 files=files,probe_files=probe_files,stats=result['summary'],updates=updates,probe=ph,in_sample=replay)
    save(ROOT/'smoke.json',summary)
    print('DIAGNOSTIC',summary['stats'],updates,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
