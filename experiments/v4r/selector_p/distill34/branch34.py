"""Batched offline suffix experiments. One complete prefix is shared only within one training case."""
from bench import *
import population
from student34 import fly, validate, identical, first_change
import options34 as opts
import response34
import argparse

@lru_cache(maxsize=4)
def load_anchor(k):
    check(k in population.LEARN,'not a fit pool')
    return verified(k)

def fetch_student(group,x):
    uid,rs=load_anchor(group)
    key=x['seed']+'_I'
    return unpack(uid,key,rs[key]['sha'])

def run_group(uid,x,group,arms,model):
    times=opts.clocks(arms)
    anchor=fetch_student(group,x)
    def make():
        cp={i*48:None for i in times.values()}
        parent=fly(x,capture=cp)
        identical(anchor,parent)
        trials={}
        for k,i in times.items():
            check_space()
            if cp[i*48] is None:
                check(len(parent['decisions'])<=i,'restart missing')
                trials[k]=None
            else:
                z=fly(x,opts.fixed(k,model),resume=cp[i*48])
                first_change(parent,z)
                check(z['decisions'][i]['state_sha256']==parent['decisions'][i]['state_sha256'],'checkpoint drift')
                trials[k]=z
        parent['trials']=trials
        return parent
    def audit(u):
        identical(u,anchor)
        check(set(u['trials'])==set(times),'trials')
        out={}
        for k,i in times.items():
            z=u['trials'][k]
            if z is None:
                check(len(u['decisions'])<=i,'missing reachable arm')
                out[k]=dict(status='NOT_REACHED',adv=None)
            else:
                validate(x,opts.fixed(k,model),z)
                check(z['restart_s']==48*i and z['decisions'][i]['state_sha256']==u['decisions'][i]['state_sha256'],'checkpoint drift')
                m=first_change(u,z)
                check(m['plan_s'] is None or m['plan_s']>=48*i,'action before exposure')
                out[k]=dict(status='MEASURED' if m['adv'] is not None else 'UNCHANGED',**m,**row(z))
        return out
    key=x['seed']+'_B'
    r=record(uid,key,x,'paired_branches',make,lambda u:None,extra=dict(group=group,arms=arms,aux=digest(model)))
    u=unpack(uid,key,r['sha'])
    return dict(**r,trials=audit(u))

def binding():
    return dict(driver=buildid(),code={s:sha((D/s).read_bytes()) for s in
          ['population.py','student34.py','response34.py','options34.py','branch34.py']})
def registered(name,rows,group,arms,model,workers):
    check(group in population.LEARN,'invalid fit cohort')
    ref_id,records=verified(group)
    tx=population.cases(group)
    check(all(r in tx for r in rows) and len({r['seed'] for r in rows})==len(rows),'cases')
    for x in rows:opts.clocks(arms[x['seed']])
    plan=dict(binding=binding(),mode='offline training actions only',group=group,tasks=rows,
              clock=48,programs=arms,aux=model,reference=ref_id)
    jobs=[(x,group,list(arms[x['seed']]),model) for x in rows]
    pool_run(name,plan,run_group,jobs,workers)
    report(name)

def report(name):
    uid,rr=verified(name,True)
    plan=read(D/'runs'/name/'plan.json')
    tasks=plan['tasks']
    aggregates={}
    logs=[]
    for x in tasks:
        r=rr[x['seed']+'_B']
        check(set(r['trials'])==set(plan['programs'][x['seed']]),'wrong actions')
        for k,row1 in r['trials'].items():
            a=aggregates.setdefault(k,[])
            a.append(row1)
            logs.append(dict(seed=x['seed'],tile=x['tile'],program=k,base_hit=r['hit'],base_d=r['d'],base_v=r['v'],
                 base_G=r['G'],**{z:row1.get(z) for z in ['status','plan_s','request_s','execute_s','physical_s','hit','d','v',
                  'time','reason','violation','margin','G','adv','recovered','lost','new_violation']}))
    summary=[]
    for k,z in sorted(aggregates.items()):
        e=[a for a in z if a['adv'] is not None]
        gains=[a['adv'] for a in e]
        stats=dict(program=k,n=len(z),measured=len(e),execution=sum(a['execute_s'] is not None for a in e),
             positive=sum(y>1.e-10 for y in gains),negative=sum(y< -1.e-10 for y in gains),
             recovered=sum(a['recovered'] for a in e),lost=sum(a['lost'] for a in e),
             violations=sum(a['new_violation'] for a in e),delta_G=float(sum(gains))/len(z))
        summary.append(stats)
        print(k,stats['measured'],stats['recovered'],stats['lost'],stats['violations'],round(stats['delta_G'],4))
    table(D/'runs'/name/'trials.csv',logs)
    table(D/'runs'/name/'summary.csv',summary)

def pilot(workers):
    # All programs on all historical cases. Extra early pressure interventions have diagnostic status only.
    source='historical'
    rows=population.cases(source)
    model=response34.fit((source,))
    print('48s response calibration',model['cv_by_tile'])
    _,rs=verified(source)
    arms={}
    for x in rows:
        r=rs[x['seed']+'_I']
        arms[x['seed']]=list(opts.DEFAULT)+list(opts.TEST_ONLY if r['d']< -5. else ())
    registered('pilot',rows,source,arms,model,workers)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--report')
    a=parser.parse_args()
    if a.report:report(a.report)
    else:pilot(a.workers)
