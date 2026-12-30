"""Independent local attribution panel. Locked inputs, three from-zero paired runs per task."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
import re
from pathlib import Path

import numpy as np
from bench import (D,check,buildid,digest,normalized,record,pool_run,read,save,
                   sha,table,unpack,verified,row)
import ablation50,compare34 as cp,evaluate34 as ev,independent44,panel54,population,student34

TAG='attribution56'
HOME=D/TAG
DEST=D/'reports'/TAG
START=764560000
N=544
ROLES=('confirm','ruletime','physical')
CONTRASTS=(('confirm','ruletime'),('confirm','physical'),('physical','ruletime'))
DISALLOWED=('CERTIFICATION_REJECTED','EXECUTION_REJECTED')


def generate():
    grid=read(population.BASE/'index.json')['grid']
    check(len(grid)==136,'grid')
    rng=np.random.default_rng([2026123006,START])
    tasks=[]
    for rep in range(4):
        for tile in rng.permutation(sorted(grid)):
            i,j=map(int,re.fullmatch(r'x(-?\d+)y(-?\d+)',tile).groups())
            a,b=rng.uniform(size=2)
            seed=str(START+len(tasks))
            x=normalized(dict(seed=seed,task='cv17_fit_'+seed+'_0',split='fit',tile=str(tile),
                target_range_km=round(2187.5+12.5*(i+a),8),target_speed_mps=round(1325+25*(j+b),8)))
            tasks.append(dict(**x,rep=rep,direction=grid[tile],source=TAG))
    return tasks


def check_cohort(tasks):
    check(len(tasks)==len({x['seed'] for x in tasks})==N and
          len({x['tile'] for x in tasks})==136 and
          set(Counter(x['tile'] for x in tasks).values())=={4},'not 136 x 4')
    check([x['seed'] for x in tasks]==[str(START+i) for i in range(N)],'seed order')


def identity():
    ablation50.protected()
    ablation50.verify_model('timing')
    parent=ev.artifact('timing')
    arms={k:ev.artifact(k) for k in ROLES}
    check(arms['confirm']['description']['parent']==digest(parent) and
          arms['confirm']['policy']==parent['policy'] and
          arms['ruletime']['policy']==ablation50.disable(parent['policy']) and
          arms['physical']['description']['algorithm']=='physical' and
          arms['confirm']['description']['audit_candidates']['physical']['measures']
          ['development']['frozen']==digest(arms['physical']) and
          all(arms[k]['binding']==parent['binding'] for k in ROLES),'unexpected intervention')
    return {k:digest(v) for k,v in arms.items()}


def design():
    tasks=generate()
    check_cohort(tasks)
    older=population.old()+panel54.generate()
    check(read(panel54.HOME/'design.json')['tasks']==older[-panel54.N:],'earlier pilot identity')
    for k in population.LEARN+population.DEVELOP+population.TEST:older+=population.cases(k)
    panel54.independent(tasks,older)
    codes={p:sha((D/p).read_bytes()) for p in ('ATTRIBUTION56_ZH.md','attribution56.py','panel54.py',
                                                'independent44.py','ablation50.py','compare34.py')}
    return dict(tasks=tasks,registration=codes,older=digest(older),binding=buildid(),
                models=identity(),arms=list(ROLES),total=N*len(ROLES))


@lru_cache(1)
def setup():
    p=read(HOME/'design.json')
    check(p==design(),'changed evaluation plan')
    return p,{r:ev.deployed(r,p['models'][r]) for r in ROLES}


def order(seed):
    offset=int(seed)-START
    check(0<=offset<N,'not attribution data')
    i=offset%3
    return ROLES[i:]+ROLES[:i]


def flights(pack):
    return {k:(pack if k=='confirm' else pack['others56'][k]) for k in ROLES}


def inspect(x,pack):
    design,actors=setup()
    check(pack['run_order']==list(order(x['seed'])) and set(pack['others56'])==set(ROLES[1:]),'run order')
    check(all(k not in pack['others56'][m] for m in ROLES[1:] for k in ('others56','run_order')),
          'nested evidence')
    for role,body in flights(pack).items():
        m=body['data']['row']
        check(body['frozen_id']==design['models'][role] and body['restart_s']==0 and
              not body['labels'] and 'teacher_sha256' not in m['controller'] and
              m['controller']['policy_sha256']==design['binding']['model'] and
              m['controller']['morph'] and independent44.endpoint(m,x)==row(body),'identity or status')
        check(body['decisions'][0]==pack['decisions'][0],'unmatched initial state')
        student34.validate(x,actors[role],body)


def simulate(uid,x):
    plan,actors=setup()
    s=x['seed']
    check(digest(plan)==uid and plan['tasks'][int(s)-START]==x,'unexpected execution')
    def make():
        new={}
        for role in order(s):
            z=student34.fly(x,actors[role])
            z['frozen_id']=plan['models'][role]
            new[role]=z
        primary=new.pop('confirm')
        primary.update(others56=new,run_order=list(order(s)))
        inspect(x,primary)
        return primary
    return record(uid,s+'_triple',x,'triple',make,lambda z:inspect(x,z),extra=plan['models'])


def review(trajectories,x):
    result=dict(seed=x['seed'],tile=x['tile'],direction=x['direction'])
    details=[]
    for m,u in trajectories.items():
        t=u['data']['row']
        z=row(u)
        check(all(math.isfinite(d) and d>=0 for d in
                  (t['wall_s'],t['controller']['inference_wall_s'],u['actor_extra_s'])),'timing')
        result[m]=z
        details.append(dict(**x,role=m,**z,choice=u['events34'][0]['method'] if u['events34'] else 'I',
            wall_s=t['wall_s'],high_s=t['controller']['inference_wall_s'],extra_s=u['actor_extra_s']))
    changes=[]
    for a,b in CONTRASTS:
        diff=student34.first_change(trajectories[b],trajectories[a])
        A,B=result[a],result[b]
        check(diff['physical_s'] is not None or (A['G'],A['hit'])==(B['G'],B['hit']),
              'score diverged without state divergence')
        changes.append(dict(seed=x['seed'],tile=x['tile'],plus=a,minus=b,**diff,
            new_rejection=int(A['reason'] in DISALLOWED and B['reason'] not in DISALLOWED),
            new_early=int(A['time']<1200<=B['time']),delta_G=A['G']-B['G']))
    return result,details,changes


def summary(data,changes):
    check_cohort(data)
    check(len(changes)==len(data)*len(CONTRASTS) and
          len({(r['seed'],r['plus'],r['minus']) for r in changes})==len(changes),'duplicated contrasts')
    out=[];pairs=[]
    for role in ROLES:
        f=[r[role] for r in data]
        check(all(q['hit'] in (0,1) and math.isfinite(q['G']) and math.isfinite(q['time'])
                  and 0<=q['time']<=1200 and q['violation'] in (0,1) for q in f),'bad outcome')
        out.append(dict(role=role,n=len(f),hits=sum(q['hit'] for q in f),
            mean_G=math.fsum(q['G'] for q in f)/len(f),early=sum(q['time']<1200 for q in f),
            violations=sum(q['violation'] for q in f),rejected=sum(q['reason'] in DISALLOWED for q in f),
            failures=json.dumps(dict(Counter(q['reason'] for q in f if not q['hit'])),sort_keys=True)))
    by_id={r['seed']:r for r in data}
    for a,b in CONTRASTS:
        df=[r for r in changes if (r['plus'],r['minus'])==(a,b)]
        check(len(df)==N and set(by_id)=={r['seed']for r in df},'missing contrasts')
        for r in df:
            x=by_id[r['seed']]
            check((x[a]['hit']>x[b]['hit'])==r['recovered'] and
                  (x[a]['hit']<x[b]['hit'])==r['lost'] and x[a]['G']-x[b]['G']==r['delta_G'],
                  'inconsistent receipt')
        primary=(a,b)==CONTRASTS[0]
        stats=cp.difference(data,a,b,primary)
        simple=independent44.paired([{t:r[t]['hit']for t in ROLES}for r in data],a,b)
        check(all(math.isclose(stats[k],v,abs_tol=1e-12) for k,v in simple.items()),'test mismatch')
        low,high=stats.pop('paired_ci',(None,None))
        stats.pop('G_ci',None)
        p=stats.pop('paired_p')
        pairs.append(dict(plus=a,minus=b,primary=primary,**stats,p=p if primary else None,
            low=low,high=high,positive=(stats['net']>0 and p<.05 and low>0) if primary else None,
            changed_plan=sum(q['plan_s'] is not None for q in df),
            changed_flight=sum(q['physical_s'] is not None for q in df),
            **{k:sum(q[k] for q in df) for k in ('new_rejection','new_early','new_violation')}))
    return out,pairs


def audit(plan):
    uid,records=verified(TAG,True)
    check(digest(plan)==uid and set(records)=={x['seed']+'_triple' for x in plan['tasks']},'all tasks')
    data=[];scores=[];changes=[]
    for x in plan['tasks']:
        key=x['seed']+'_triple'
        rec=records[key]
        z=unpack(uid,key,rec['sha'])
        inspect(x,z)
        check(all(rec[k]==v for k,v in row(z).items()) and
              rec['method']=='triple' and rec['tile']==x['tile'] and rec['seed']==x['seed'],'flight receipt')
        r,y,t=review(flights(z),x)
        data.append(r)
        scores.extend(y)
        changes.extend(t)
    out,pairs=summary(data,changes)
    names={'cases.csv':scores,'effects.csv':changes,'counts.csv':out,'contrasts.csv':pairs}
    for k,v in names.items():table(DEST/k,v)
    save(DEST/'receipt.json',dict(plan=uid,n=len(data),flights=len(scores),records=digest(records),
        files={k:sha((DEST/k).read_bytes()) for k in names}))
    print('verified',len(data),len(scores),[(r['role'],r['hits']) for r in out],pairs[0])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('register','run','report'))
    parser.add_argument('--workers',type=int,choices=range(1,6),default=5)
    args=parser.parse_args()
    if args.command=='register':
        p=design()
        save(HOME/'design.json',p)
        print('locked',digest(p),p['total'])
    else:
        p,_=setup()
        if args.command=='run':
            pool_run(TAG,p,simulate,[(x,)for x in p['tasks']],args.workers)
        audit(p)
