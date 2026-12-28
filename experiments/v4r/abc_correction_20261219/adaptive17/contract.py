"""Immutable sampling, model and physical contracts for Adaptive17."""
from pathlib import Path
import os
import math
from collections import Counter
from copy import deepcopy
from . import space
from .arm import ARM, PAIRED, FIXED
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
WORKERS = int(os.environ.get("ADAPTIVE17_PAIRED_WORKERS", "96")) if PAIRED else 96
if WORKERS not in (48, 96):
    raise ValueError("paired execution requires a sealed 48- or 96-core allocation")
START = dict(fit=47100000, hold=47200000, admit=47300000, search=47400000,
             refresh=47600000, final=47700000)
SPEC = dict(schema='adaptive17/2', training_seed=17, round_limit=12, no_growth=3, workers=WORKERS,
            budgets=dict(fit=160, hold=32, admit=192, search_batch=24, refresh_per_cell=20,
                         independent_per_cell=4, cells=168, total=18240),
            final_methods=['teacher','v15','prior_ars','bc','dagger','ars_if_accepted'],
            fields=START, labels='BC teacher then visited student states; only fresh paired witnesses',
            policy='initial random, accepted warm starts, frozen BC scaling, two full heads',
            selector='Center17 ref: 0.25 reference drag weight at zero only, all actors',
            gate=dict(core_loss_max_pp=2., stable_min_pct=80., individual_min_n=10,
                      mean_return='strictly higher', global_hits='nondecreasing',
                      frontier='nondecreasing hits and mean G for all unprotected, new and existing separately',
                      strata=['core','historical_mastered','existing','new','unwitnessed'],
                      quota='one per protected and focus cell, then rotate protected minimum quotas',
                      shortfall='report insufficient evidence and still veto observed hit loss per cell',
                      safety='no new physical event, no increase in failed or any refusal class'),
            search_seed=173141, ars={k:search.SPEC[k] for k in
                          ('rounds','directions','elite','scale','sigma','alpha','sd_floor','radius','trial_radius')})

if space.CENTER_ONLY:
    START = dict(fit=48100000, hold=48200000, admit=48300000, refresh=48600000, final=48700000)
    SPEC.update(schema='adaptive17/center/1', fields=START, no_growth=None, ars=None,
                search_seed=None, final_methods=['teacher','v15','prior_ars','bc','dagger'],
                sampling=dict(bounds=list(space.BOUNDS), step=list(space.STEP), seed=space.SEED,
                              law='equal counts per quadrant, independent uniform within, upper edges excluded'),
                budgets=dict(fit=160, hold=32, admit=192, refresh_per_cell=20,
                             independent_per_cell=space.PER_CELL, cells=4, total=13040))
    SPEC['gate']['quota']='all four core strata, 48 fresh paired tasks per stratum'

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

def identity(final_sha, *, workers=WORKERS):
    from . import learn, space
    # The immutable physical checkout is distinct from the current study revision.
    check(workers in (48,96) and (not PAIRED or workers==WORKERS),'worker count differs from sealed runtime')
    old = c.identity({}, workers, False)
    sim = ca.runtime()
    cfg = c.CFG
    check(cfg['execution']['update_s']==3 and cfg['execution']['morph']['transition_s']==8 and
          cfg['mission']['duration_s']==1200 and cfg['mission']['decision_s']==12 and
          cfg['hit']==dict(range_km=5.,speed_mps=25.) and sim.start==1262 and
          pc.OBS_DIM==30 and pc.CYCLE==48 and pc.HIDDEN==48 and c.SEED==17 and
          cfg['aero']['active']=='F8D2000B' and cfg['actions']['morph_levels']==[0.,.2,.4,.6,.8,1.],
          'physics or controller mismatch')
    check(len(space.initialize()['cells'])==SPEC['budgets']['cells'],'grid changed')
    if space.CENTER_ONLY:
        check([list(space.BOUNDS[:2]),list(space.BOUNDS[2:])]==c.DESIGN['intervals_km_mps']
              and SPEC['ars'] is None and len(START)==5, 'center domain or stage drift')
    models=templates()
    rev=(BASE/'revision.txt').read_text().strip()
    check(len(rev)==40 and old['driver']==rev and old['source']['commit']==c.PIN, 'unbound revision')
    check(SPEC['round_limit']==space.LIMIT and old['physics']['candidate_count']==2091, 'contract drift')
    sources = {p.relative_to(BASE).as_posix():file_sha256(p)
               for p in sorted(SRC.iterdir()) if p.is_file() and p.suffix in ('.py','.sh','.sbatch','.md','.json','.c')}
    contract=dict(design=dict(SPEC,workers=workers), fit=learn.SPEC, initial_grid=digest(space.initialize()),
                  revision=rev, study_files=sources, manifest_sha=file_sha256(BASE/'adaptive.sha256'),
                  old_models={m:p['sha256'] for m,p in models.items()}, runtime=old,
                  teacher_sha=c.teacher_model()['sha256'], independent_manifest=final_sha,
                  new_history_sha=file_sha256(BASE/'inputs/core_history.json'))
    if PAIRED:
        check(space.CENTER_ONLY and os.environ.get('ADAPTIVE17_OPEN')=='1',
              'paired maps require the OPEN execution profile')
        from . import fast_aero
        contract.update(arm=ARM, paired_aero=fast_aero.identity(), geometry_lock=ca.LOCK if FIXED else None,
                        paired_schema='open100/paired-maps/1')
    return dict(**contract, id=digest(contract))

def cases(draws, generation, split):
    check(split in START and 0<=generation<=13 and len(draws)<5000,'stage identity')
    if space.CENTER_ONLY:
        check((generation==0 if split=='final' else generation==13 if split=='refresh' else generation<=12),
              'wrong center generation')
    records=[]
    for j,x in enumerate(draws):
        seed=START[split]+(0 if split=='final' else generation*5000)+j
        key=f'ad17_{split}_{seed}_0'
        target=dict(name=key,range_km=float(x['range_km']),speed_mps=float(x['speed_mps']))
        check(math.isfinite(target['range_km']) and math.isfinite(target['speed_mps']),'bad target')
        if space.CENTER_ONLY:
            check(space.locate(target['range_km'],target['speed_mps'])==x['cell'],'wrong center stratum')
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

def admission_summary(points, state):
    """Recreate the entire sampling plan before consulting either policy's results."""
    from . import space
    rules=SPEC['gate']
    check(len(points)==SPEC['budgets']['admit'] and not state['refreshed'], 'incomplete admission plan')
    check(rules['individual_min_n']==space.MIN_N and tuple(rules['strata'])==space.ADMISSION_GROUPS,
          'admission specification drift')
    g=points[0]['generation']
    if g==SPEC['round_limit']+1:
        check(not space.CENTER_ONLY,'no center search')
        # ARS has no new fit pass. Its search set contributes focus cells, never witnesses.
        search_n=SPEC['ars']['rounds']*SPEC['budgets']['search_batch']
        focus={x['cell'] for x in space.propose(state,g,search_n,'fit')}
    else:
        check(g==state['generation'] and 0<=g<=SPEC['round_limit'],'stale fit snapshot')
        focus={k for k,c in state['cells'].items() if any(e['generation']==g for e in c['evidence'])}
    expected=cases(space.propose(state,g,len(points),'admit',focus=focus),g,'admit')
    plan_digest=digest(expected)
    check(digest(points)==plan_digest,'admission plan changed')
    counts=Counter(x['cell'] for x in expected)
    strata=Counter(x['admission_group'] for x in expected)
    groups={x['cell']:x['admission_group'] for x in expected}
    protected={k:counts[k] for k in sorted(groups) if groups[k] in space.PROTECTED_GROUPS}
    minimum=rules['individual_min_n']
    short=[k for k,n in protected.items() if n<minimum]
    return dict(generation=g,fit_generation=state['generation'],plan_digest=plan_digest,
                cell_groups=groups,group_counts={k:strata[k] for k in rules['strata']},
                protected_counts=protected,minimum_n=minimum,
                sufficient_cells=[k for k,n in protected.items() if n>=minimum],
                insufficient_cells=short,coverage_status='INSUFFICIENT_EVIDENCE' if short else 'FULL_QUOTA')

def gate(points, parents, candidates, state):
    admission=admission_summary(points,state)
    return _paired_gate(points,parents,candidates,admission)

def _paired_gate(points,parents,candidates,admission):
    """The caller first reconstructs its own immutable admission manifest."""
    check(len(points)==len(parents)==len(candidates)>0,'gate denominator')
    stable=set(admission['protected_counts'])
    for rec,a,b in zip(points, parents, candidates, strict=True):
        case=rec['case']
        check(case['split']=='admit' and all(r['case_id']==case['case_id'] and
            r['scenario_id']==case['scenario_id'] and r['level']=='L2' and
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
        if name in ('frontier','new','existing'):
            if b['hits']<a['hits'] or b['mean_G']<a['mean_G']:why.append(name.upper()+'_REGRESSION')
        elif name=='retain' or name.startswith('cell_'):
            rules=SPEC['gate']
            if 100*(a['hits']-b['hits'])>rules['core_loss_max_pp']*len(ind):
                why.append('RETENTION_LOSS:'+name)
            if (len(ind)>=rules['individual_min_n'] and 100*a['hits']>=rules['stable_min_pct']*len(ind)
                    and 100*b['hits']<rules['stable_min_pct']*len(ind)):why.append('MINIMUM:'+name)
    group('retain',lambda z:z in stable)
    group('frontier',lambda z:z not in stable)
    for name in SPEC['gate']['strata']:
        group(name,lambda z:admission['cell_groups'][z]==name)
    for z in sorted(stable):
        # An undersampled cell cannot certify the 80% floor, but its losses still count.
        group('cell_'+z,lambda u:u==z)
    return dict(accepted=not why,reasons=why,parent_metrics=p,candidate_metrics=q,groups=groups,admission=admission,
                rescued=sum(b['hit'] and not a['hit'] for a,b in zip(parents,candidates)),
                lost=sum(a['hit'] and not b['hit'] for a,b in zip(parents,candidates)))

def shifted(parent, theta, run_id):
    check(not space.CENTER_ONLY, 'ARS disabled in center')
    u=np.asarray(theta,dtype=float)
    check(u.shape==(6,) and np.isfinite(u).all() and np.max(abs(u))<=SPEC['ars']['trial_radius'],'invalid ARS shift')
    if not u.any():return parent
    p=deepcopy(parent)
    d=search.offsets(u)
    p['correction_head'][-1]=(np.asarray(p['correction_head'][-1])+d).tolist()
    p['adaptive_ars']=dict(parent=p.pop('sha256'),experiment=run_id,offset=d.tolist(),theta=u.tolist())
    p['sha256']=digest(p)
    return pc.verify_policy(p,cfg=c.CFG)
