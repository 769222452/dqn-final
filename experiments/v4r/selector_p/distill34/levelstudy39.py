"""Matched prospective replay of the tolerance audit on training tasks only."""
from bench import *
import population, tiers39, energy35, student34, sweep35
from functools import lru_cache

@lru_cache(4)
def auxiliary(group):
    p=read(D/'runs'/('energy_'+group)/'plan.json')
    check(p['group']==group and p['binding']==buildid() and
           p['files']==sweep35.signature('energy35'),'wrong continuation batch')
    return p['aux']

def replaced(mode,aux):
    check(mode in energy35.DEFAULT and mode!='joint','wrong study arm')
    act=tiers39.reference()
    beta=np.asarray(aux['forecast']['beta'])
    def f(h,p):
        if p.tick<energy35.clock(mode):return p.student,None
        return act(h,p,mode,beta),mode
    return f

def flight(uid,x,arm,group):
    fn=replaced(arm,auxiliary(group))
    def run():return student34.fly(x,fn)
    def review(q):
        check(q['restart_s']==0,'not from the beginning')
        student34.validate(x,fn,q)
    return record(uid,x['seed']+'_'+arm,x,'tolerant',run,review,extra=dict(arm=arm))

def register(group):
    check(group in population.LEARN,'no dev or test')
    base='energy_'+group
    uid,rs=verified(base,True)
    a=D/'reports/levels39'
    index=read(a/(group+'.json'))
    rows=readt(a/(group+'.csv'))
    dut=sha(Path(tiers39.__file__).read_bytes())
    check(index['source']==uid and index['entry']==dut,'error ledger identity')
    check({(x['seed'],x['mode'])for x in rows}==
        {(r['seed'],m)for r in rs.values() for m,z in r['trials'].items() if z['status']!='NOT_REACHED'},'coverage')
    check(len(rows)==len({(x['seed'],x['mode'])for x in rows}),'duplicate')
    tasks={x['seed']:x for x in population.cases(group)}
    jobs=[(tasks[x['seed']],x['mode'],group)for x in rows if int(x['changed_proposal'])]
    plan=dict(entry=sha(Path(__file__).read_bytes()),audit=dut,energy=uid,group=group,
          rule=sha(Path(tiers39.improve38.__file__).read_bytes()),requests=digest(rows),
          jobs=jobs,aux=auxiliary(group),binding=buildid(),method='tolerance on proposal tie')
    return jobs,plan,rs

def main(group):
    jobs,plan,rs=register(group)
    check(jobs,'no changed proposals')
    run='level_'+group
    pool_run(run,plan,flight,jobs)
    uid,observed=verified(run,True)
    v=[]
    for x,arm,_ in jobs:
        s=x['seed'];m=s+'_B';key=s+'_'+arm
        src=unpack(plan['energy'],m,rs[m]['sha'])
        p=src['trials'][arm]
        y=unpack(uid,key,observed[key]['sha'])
        check(y['restart_s']==0 and all(observed[key][k]==b for k,b in row(y).items()),'replayed output')
        changes=student34.first_change(p,y)
        check(changes['plan_s'] is not None,'tie did not affect real plan')
        v.append(dict(seed=s,mode=arm,I=row(src)['hit'],A=row(p)['hit'],B=row(y)['hit'],
               d0=row(p)['d'],v0=row(p)['v'],d1=row(y)['d'],v1=row(y)['v'],**changes))
    out=D/'reports/levels39'
    table(out/(run+'.csv'),v)
    print('metric = initial heuristic vs tolerance-aligned. changed cases only',len(v),
          {k:sum(b[k]for b in v)for k in ('A','B','lost','recovered','new_violation')})

if __name__=='__main__':
    for name in sys.argv[1:]:main(name)
