"""Immutable sampling, model and physical contracts for Adaptive17."""
from pathlib import Path
import os
import math
from collections import Counter
from copy import deepcopy
import center17 as c
from center17 import ca, pc, check, digest, file_sha256, np

SRC = Path(__file__).resolve().parent
BASE = SRC.parent
ROOT = Path(os.environ['ADAPTIVE17_ROOT']).resolve()
os.environ.setdefault('ARS17_ROOT', str(ROOT/'disabled'))
os.environ.setdefault('EARLY17_ROOT', str(ROOT/'disabled'))
from ars17 import search
from early17 import policy as prior

HIST = {'v15': 'f1c24494561f89f02b7e07a1021c3c64147506c5950ebfd86c8dd311b89bcb4a',
        'prior_ars': '10754cbb311303702c06fe6c425e426f0c3b81f382b92a29e05259b47ec3dd47'}
WORKERS = 96
START = dict(fit=47100000, hold=47200000, admit=47300000, search=47400000,
             refresh=47600000, final=47700000)
SPEC = dict(schema='adaptive17/1', training_seed=17, round_limit=12, no_growth=3, workers=WORKERS,
            budgets=dict(fit=160, hold=32, admit=192, search_batch=24, refresh_per_cell=20,
                         independent_per_cell=4, cells=168, total=18240),
            final_methods=['teacher','v15','prior_ars','bc','dagger','ars_if_accepted'],
            fields=START, labels='BC teacher then visited student states; only fresh paired witnesses',
            policy='initial random, accepted warm starts, frozen BC scaling, two full heads',
            selector='Center17 ref: 0.25 reference drag weight at zero only, all actors',
            gate=dict(core_loss_max_pp=2., stable_min_pct=80., individual_min_n=10,
                      mean_return='strictly higher', global_hits='nondecreasing',
                      frontier='nondecreasing hits and mean G if present',
                      safety='no new physical event, no increase in failed or any refusal class'),
            search_seed=173141, ars={k:search.SPEC[k] for k in
                          ('rounds','directions','elite','scale','sigma','alpha','sd_floor','radius','trial_radius')})

def save(path, obj):
    c.atom(path, c.encode(ca.json_value(obj)))

def templates():
    files = {'v15':'v15.json','prior_ars':'final.json'}
    models = {}
    for name, filename in files.items():
        p = pc.verify_policy(c.read(SRC/'baselines'/filename), cfg=c.CFG)
        check(p['sha256']==HIST[name] and p['fit_identity']['version']==15 and
              p['seed']==17 and p['drag_model']==c.teacher_model(), 'baseline changed')
        models[name] = p
    return models

def identity(final_sha):
    from . import learn, space
    # The immutable physical checkout is distinct from the current study revision.
    old = c.identity({}, WORKERS, False)
    sim = ca.runtime()
    cfg = c.CFG
    check(cfg['execution']['update_s']==3 and cfg['execution']['morph']['transition_s']==8 and
          cfg['mission']['duration_s']==1200 and cfg['mission']['decision_s']==12 and
          cfg['hit']==dict(range_km=5.,speed_mps=25.) and sim.start==1262 and
          pc.OBS_DIM==30 and pc.CYCLE==48 and pc.HIDDEN==48 and c.SEED==17 and
          cfg['aero']['active']=='F8D2000B' and cfg['actions']['morph_levels']==[0.,.2,.4,.6,.8,1.],
          'physics or controller mismatch')
    check(len(space.initialize()['cells'])==SPEC['budgets']['cells'],'grid changed')
    models=templates()
    rev=(BASE/'revision.txt').read_text().strip()
    check(len(rev)==40 and old['driver']==rev and old['source']['commit']==c.PIN, 'unbound revision')
    check(SPEC['round_limit']==space.LIMIT and old['physics']['candidate_count']==2091, 'contract drift')
    sources = {p.relative_to(BASE).as_posix():file_sha256(p)
               for p in sorted(SRC.iterdir()) if p.is_file() and p.suffix in ('.py','.sh','.sbatch','.md','.json')}
    contract=dict(design=SPEC, fit=learn.SPEC, initial_grid=digest(space.initialize()),
                  revision=rev, study_files=sources, manifest_sha=file_sha256(BASE/'adaptive.sha256'),
                  old_models={m:p['sha256'] for m,p in models.items()}, runtime=old,
                  teacher_sha=c.teacher_model()['sha256'], independent_manifest=final_sha,
                  new_history_sha=file_sha256(BASE/'inputs/core_history.json'))
    return dict(**contract, id=digest(contract))

def cases(draws, generation, split):
    check(split in START and 0<=generation<=13 and len(draws)<5000,'stage identity')
    records=[]
    for j,x in enumerate(draws):
        seed=START[split]+(0 if split=='final' else generation*5000)+j
        key=f'ad17_{split}_{seed}_0'
        target=dict(name=key,range_km=float(x['range_km']),speed_mps=float(x['speed_mps']))
        check(math.isfinite(target['range_km']) and math.isfinite(target['speed_mps']),'bad target')
        case=dict(case_id=key,target_id=key,scenario_id=f'L2_{seed}',
                  scenario=c.asdict(c.scenario('L2',seed,c.CFG)),slot=0,split=split,stream=17,target=target)
        records.append(dict(x, generation=generation,split=split,case=case))
    return ca.json_value(records)

def indexes(records):
    return [(r['case']['scenario']['seed'], (r['case']['target']['range_km'],r['case']['target']['speed_mps'])) for r in records]

def claim(records, registry):
    # Each row represents a paired unit. Methods reuse exactly that row.
    for seed,xy in indexes(records):
        check(seed not in registry and xy not in registry, 'repeated target or field')
        registry.update([seed,xy])

def metrics(rows):
    check(len(rows)>0, 'empty outcomes')
    counts=Counter(r['failure_category'] for r in rows)
    return dict(n=len(rows), hits=sum(int(r['hit']) for r in rows),
                mean_G=math.fsum(r['G'] for r in rows)/len(rows),
                failed=sum(int(r['failed']) for r in rows),
                physical=sum(int(r['physical_violation']) for r in rows),
                categories=dict(counts), min_margin=min(r['min_margin'] for r in rows),
                mean_switches=sum(r['n_switches'] for r in rows)/len(rows))

def gate(points, parents, candidates, stable):
    check(len(points)==len(parents)==len(candidates)>0,'gate denominator')
    for rec,a,b in zip(points, parents, candidates, strict=True):
        case=rec['case']
        check(case['split']=='admit' and all(r['case_id']==case['case_id'] and
            r['seed']==case['scenario']['seed'] and r['target_range_km']==case['target']['range_km']
            and r['target_speed_mps']==case['target']['speed_mps'] for r in [a,b]),'unpaired comparison')
    p=metrics(parents)
    q=metrics(candidates)
    why=[]
    if q['hits']<p['hits']:why.append('HIT_REGRESSION')
    if q['mean_G']<=p['mean_G']:why.append('NO_RETURN_GAIN')
    if q['failed']>p['failed']:why.append('INTERRUPT_REGRESSION')
    if any(b['physical_violation'] and not a['physical_violation'] for a,b in zip(parents,candidates)):
        why.append('NEW_PHYSICAL_EVENT')
    for k in ('CERTIFICATION_REJECTED','EXECUTION_REJECTED','AERODYNAMIC_MODEL_DOMAIN_EXIT'):
        if q['categories'].get(k,0)>p['categories'].get(k,0):why.append(k)
    groups={}
    def group(name, keep):
        ind=[i for i,x in enumerate(points) if keep(x['cell'])]
        if not ind:return
        a,b=[metrics([arr[i] for i in ind]) for arr in [parents,candidates]]
        groups[name]=dict(parent=a, candidate=b)
        if name=='frontier':
            if b['hits']<a['hits'] or b['mean_G']<a['mean_G']:why.append('FRONTIER_REGRESSION')
        else:
            rules=SPEC['gate']
            if 100*(a['hits']-b['hits'])>rules['core_loss_max_pp']*len(ind):
                why.append('RETENTION_LOSS:'+name)
            if (len(ind)>=rules['individual_min_n'] and 100*a['hits']>=rules['stable_min_pct']*len(ind)
                    and 100*b['hits']<rules['stable_min_pct']*len(ind)):why.append('MINIMUM:'+name)
    group('retain',lambda z:z in stable)
    group('frontier',lambda z:z not in stable)
    for z in sorted(stable):
        if sum(x['cell']==z for x in points)>=SPEC['gate']['individual_min_n']:
            group('cell_'+z,lambda u:u==z)
    return dict(accepted=not why,reasons=why,parent_metrics=p,candidate_metrics=q,groups=groups,
                rescued=sum(b['hit'] and not a['hit'] for a,b in zip(parents,candidates)),
                lost=sum(a['hit'] and not b['hit'] for a,b in zip(parents,candidates)))

def shifted(parent, theta, run_id):
    u=np.asarray(theta,dtype=float)
    check(u.shape==(6,) and np.isfinite(u).all() and np.max(abs(u))<=SPEC['ars']['trial_radius'],'invalid ARS shift')
    if not u.any():return parent
    p=deepcopy(parent)
    d=search.offsets(u)
    p['correction_head'][-1]=(np.asarray(p['correction_head'][-1])+d).tolist()
    p['adaptive_ars']=dict(parent=p.pop('sha256'),experiment=run_id,offset=d.tolist(),theta=u.tolist())
    p['sha256']=digest(p)
    return pc.verify_policy(p,cfg=c.CFG)
