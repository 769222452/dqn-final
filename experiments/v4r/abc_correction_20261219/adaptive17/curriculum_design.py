"""Frozen training-only expansion rules. Distinct roles for learning, progression and retention."""
from collections import Counter
import random
from . import contract as t, space
from .contract import check, c, ca, digest

SIDES=('short','long','slow','fast')
CENTER=tuple(f'r0{i}v0{j}' for i in range(2) for j in range(2))
ROUNDS=12
WORKERS=48
ORIGIN=11
LIMIT=3
OFFSET={'fit':53100000,'hold':53200000,'admit':53300000,'evaluation':53400000}
SIZES=dict(fit=160,hold=32,admit=192,evaluation=672)
TRAIN= {1:[26],2:[10,16],3:[7,7,12]}
HOLD= {1:[5],2:[2,3],3:[1,1,3]}
MAX_FLIGHTS=ROUNDS*(2*192+384)+(ROUNDS-1)*160+4*672


def grid():
    cells={}
    for i in range(2):
        for j in range(2):
            cells[f'r0{i}v0{j}']=dict(direction='center',depth=0,
                bounds=[2225+25*i,2250+25*i,1400+50*j,1450+50*j])
    for k in range(1,LIMIT+1):
        for name,bounds in zip(SIDES,[
            [2225-12.5*k,2225-12.5*(k-1),1400,1500],
            [2275+12.5*(k-1),2275+12.5*k,1400,1500],
            [2225,2275,1400-25*k,1400-25*(k-1)],
            [2225,2275,1500+25*(k-1),1500+25*k]],strict=True):
            cells[name+str(k)]=dict(direction=name,depth=k,bounds=bounds)
    return cells


CELLS=grid()
SPEC=ca.json_value(dict(schema='adaptive17/center11-curriculum/1',seed=17,rounds=ROUNDS,
    physical='same as sequential center',start_generation=ORIGIN,optimizer='sequential; original 50% current mass',
    gate=t.SPEC['gate'],cells=CELLS,sides=list(SIDES),cap_per_side=LIMIT,
    first_depth=1,growth='pre-admission retained actor, current fit only; center pooled and side frontier each '
        'n>=10, hit>=90%, no interruptions or violations; at most one layer per side per round',
    protected='original center + all sides ever meeting mastery on retained actor at fit; all protected n>=12',
    fit_per_center_cell=14,hold_per_center_cell=3,fit_per_side=TRAIN,hold_per_side=HOLD,
    admission='12 per center cell, 36 per direction split equally over open layers',
    evaluation='42 paired independent cases per cell across all 16; report open and unopened separately',
    targets='independent uniform continuous draws inside each cell; half-open, no corners',
    workers=WORKERS,sizes=SIZES,max_new_flights=MAX_FLIGHTS,fields=OFFSET,coordinate_seed=20261224531,
    strategies=['start','champion','latest','teacher'],test_access=False))


def depths(initial=1):
    check(type(initial) is int and 1<=initial<=LIMIT,'bad depth')
    return dict.fromkeys(SIDES,initial)


def quotas(d,split):
    check(set(d)==set(SIDES) and all(type(i) is int and 1<=i<=LIMIT for i in d.values()),
          'invalid frontier')
    if split=='evaluation':
        return dict.fromkeys(CELLS,42)
    counts=dict.fromkeys(CENTER,dict(fit=14,hold=3,admit=12)[split])
    for side in SIDES:
        n=d[side]
        ranks={'fit':TRAIN[n],'hold':HOLD[n],'admit':[36//n]*n}[split]
        counts.update({side+str(i):m for i,m in enumerate(ranks,1)})
    check(all(n>0 for n in counts.values()) and sum(counts.values())==SIZES[split],'incomplete quota')
    return counts


def sample(d,r,split,groups=None):
    check(space.CENTER_ONLY and WORKERS==SPEC['workers']==48 and split in SIZES and
          ((r==0 and split=='evaluation') or (1<=r<=ROUNDS and split!='evaluation')),
          'invalid curriculum split')
    counts=quotas(d,split)
    check((split=='admit' and groups is not None and set(groups)==set(counts)) or
          (split!='admit' and groups is None),'missing or foreign strata')
    offset=OFFSET[split]+1000*r
    rng=random.Random(SPEC['coordinate_seed']+offset)
    keys=[k for k,n in sorted(counts.items()) for _ in range(n)]
    rng.shuffle(keys)
    rows=[]
    for j,k in enumerate(keys):
        cell=CELLS[k]
        a,b,u,v=cell['bounds']
        x,y=a+rng.random()*(b-a),u+rng.random()*(v-u)
        check(a<=x<b and u<=y<v,'out-of-cell value')
        seed=offset+j
        name=f'cc17_{split}_{seed}_0'
        target=dict(name=name,range_km=x,speed_mps=y)
        case=dict(case_id=name,target_id=name,scenario_id=f'L2_{seed}',scenario=c.asdict(
            c.scenario('L2',seed,c.CFG)),slot=0,split=split,stream=17,target=target)
        row=dict(cell=k,direction=cell['direction'],depth=cell['depth'],generation=ORIGIN+r if r else 0,
                 curriculum_round=r,case=case,range_km=x,speed_mps=y,split=split)
        if groups is not None:
            row.update(admission_group=groups[k],
                protected_quota=counts[k] if groups[k] in space.PROTECTED_GROUPS else 0)
        rows.append(row)
    return ca.json_value(rows)


def _mastered(m):
    return (m['n']>=10 and m['hits']*10>=9*m['n'] and not m['failed'] and not m['physical'])


def observe(d,r,fit,roles,history,model):
    """Only the retained actor's fresh fit observations authorize expansion."""
    check(len(history)==r-1 and (not history or d==history[-1]['next_depths'])
          and fit==sample(d,r,'fit') and set(roles)=={'teacher','student','retained'},
          'training snapshot not reproducible')
    snap=fit_snapshot(d,r,fit,roles,history,model,quotas(d,'fit'))
    nxt=d.copy()
    if r<ROUNDS and _mastered(snap['core_fit']):
        for side in SIDES:
            n=d[side]
            if n<LIMIT and _mastered(snap['fit_metrics'][side+str(n)]):
                nxt[side]+=1
    return dict(snap,next_depths=nxt)


def fit_snapshot(d,r,fit,roles,history,model,keys):
    check(set(roles)=={'teacher','student','retained'},'missing progression role')
    registry={k:[] for k in keys}
    witnessed=set()
    for p,ref,stu,ret in zip(fit,roles['teacher'],roles['student'],roles['retained'],strict=True):
        case=p['case']
        check(all(x['row']['case_id']==case['case_id'] and x['row']['seed']==case['scenario']['seed']
                  for x in (ref,stu,ret)) and ret['row']['controller']['policy_sha256']==model
              and 'policy_sha256' not in ref['row']['controller'],'incorrect progression evidence')
        k=p['cell']
        registry[k].append(ret['row'])
        if any(x['row']['hit'] for x in (ref,stu,ret)):
            witnessed.add(k)
    stats={k:t.metrics(v) for k,v in registry.items()}
    core=t.metrics([x for k in CENTER for x in registry[k]])
    old_witness=set(history[-1]['witnessed']) if history else set()
    protected=set(history[-1]['protected']) if history else set(CENTER)
    protected.update(k for k,m in stats.items() if _mastered(m))
    reached=old_witness|witnessed
    groups={k:('core' if k in CENTER else 'historical_mastered' if k in protected else
               'existing' if k in old_witness else 'new' if k in witnessed else 'unwitnessed')
            for k in registry}
    return dict(depths=d.copy(),core_fit=core,fit_metrics=stats,
                progression_model=model,witnessed=sorted(reached),protected=sorted(protected),groups=groups)


def admission(snapshot,r,points):
    groups=snapshot['groups']
    check(points==sample(snapshot['depths'],r,'admit',groups),'admission assignment changed')
    return assignment(snapshot,r,points)


def assignment(snapshot,r,points):
    groups=snapshot['groups']
    counts=Counter(p['cell'] for p in points)
    protected={k:counts[k] for k in snapshot['protected']}
    check(set(protected)=={k for k,g in groups.items() if g in space.PROTECTED_GROUPS}
          and min(counts.values())>=space.MIN_N and set(groups.values())<=set(t.SPEC['gate']['strata']),
          'unprotected stratum')
    by_group=Counter(p['admission_group'] for p in points)
    return dict(generation=ORIGIN+r,fit_generation=ORIGIN+r,plan_digest=digest(points),
                cell_groups=groups,group_counts={k:by_group[k] for k in t.SPEC['gate']['strata']},
                protected_counts=protected,minimum_n=space.MIN_N,sufficient_cells=sorted(protected),
                insufficient_cells=[],coverage_status='FULL_QUOTA')
