"""Audit the offline action lookup against the actual actor on its own history.

This is a training diagnostic, never an estimate of independent performance.
Neither task IDs nor reference results are passed into the online actor.
"""
from bench import *
import argparse, evaluate34, student34, population, value35
import select35, compare34

def rollout_key(actor,u):
    v,_,_,_=runtime()
    dispatch=student34.Dispatch(v.choose,actor,v)
    first=u['decisions'][0]['obs']
    for q in u['decisions']:
        y=dispatch('I',None,first,q,None)
        if dispatch.events:
            return dispatch.events[0]['method'],q['index']
        check(y==q['action'],'undeclared early change')
    return None,None

def offline(policy,r):
    if 'constant'in policy:
        a=policy['constant']
        return a if value35.choice_clock(policy['spec'])[a] in r['x'] else None
    return value35.first(value35.infer([r],policy['heads'])[r['seed']],policy['setting'])

def audit(model_name,run,fit_rows=True):
    b=evaluate34.artifact(model_name)
    uid,items=verified(run,True)
    plan=read(D/'runs'/run/'plan.json')
    k=plan['group']
    check(k in population.LEARN and run in b['training'] and b['training'][run]==uid,'training diagnostics only')
    act=evaluate34.deployed(model_name,digest(b))
    if fit_rows:
        check(b['entry']=='value35','unexpected learned gate')
        p=b['policy']
        aux={r['seed']:r for r in value35.data(run,p['spec'])}
    rows=[]
    for x in plan['tasks']:
        s=x['seed'];r=items[s+'_B']
        u=unpack(uid,r['key'],r['sha'])
        a,j=rollout_key(act,u)
        if fit_rows:
            check(a==offline(p,aux[s]),'offline and online choices differ')
            check((not a) or j==value35.choice_clock(p['spec'])[a],'invalid choice time')
        chosen=u if not a else u['trials'][a]
        check(chosen is not None,'unobserved return')
        student34.validate(x,act,chosen)
        truth=row(chosen)
        if fit_rows:
            q=select35.score(aux[s],model_name,a,'TRAINING')
            check(q['J']==truth['hit'] and q['gain_G']==truth['G']-r['G'],'offline and online outcomes differ')
        rows.append(dict(seed=s,tile=x['tile'],choice=a or 'I',tick=j,**truth,**student34.first_change(u,chosen)))
    check(len(rows)==len(population.cases(k))==len({r['seed'] for r in rows}),'unexpected cohort size')
    root=D/'reports'/('replay_'+model_name+'_'+run)
    table(root/'checks.csv',rows)
    save(root/'identity.json',dict(training_only=True,model=digest(b),run=uid,replay=sha(Path(__file__).read_bytes()),
         denominator=len(rows),actions_checked=fit_rows))
    print(model_name,run,len(rows),'identical action and outcome',Counter(r['choice'] for r in rows))
    return rows

def pick(rows,n):
    order=sorted(rows,key=lambda r:sha(('check35'+r['seed']).encode()))
    found={}
    for r in order:
        if len(found)>=n:break
        found.setdefault(r['choice'],r)
    out=list(found.values())
    for r in order:
        if len(out)>=n:break
        if r not in out:out.append(r)
    check(len(out)==n,'check count')
    return out

def reflight(model_name,run,n=8):
    rows=audit(model_name,run)
    chosen=pick(rows,n)
    tasks=read(D/'runs'/run/'plan.json')['tasks']
    xmap={x['seed']:x for x in tasks}
    j=digest(evaluate34.artifact(model_name))
    key='livecheck_'+model_name+'_'+run+'_'+str(n)
    plan=dict(training_only=True,frozen=j,origin=verified(run)[0],jobs=chosen,entry=sha(Path(__file__).read_bytes()))
    pool_run(key,plan,evaluate34.simulate,[(xmap[r['seed']],model_name,j)for r in chosen],min(n,5))
    base,items=verified(run,True)
    uid,rr=verified(key,True)
    for r in chosen:
        s=r['seed']
        x=items[s+'_B'];y=rr[s+'_J']
        u=unpack(base,x['key'],x['sha'])
        v=unpack(uid,y['key'],y['sha'])
        z=u if r['choice']=='I' else u['trials'][r['choice']]
        check(z['events34']==v['events34'] and v['restart_s']==0,'invalid live replay')
        student34.identical(v,z)
    save(D/'runs'/key/'verified.json',dict(n=n,model=j,origin=base,rerun=uid,identical=True))
    print(key,'reflown with exact agreement',n)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('run')
    parser.add_argument('--live',type=int,default=0)
    args=parser.parse_args()
    if args.live:reflight(args.model,args.run,args.live)
    else:audit(args.model,args.run)
