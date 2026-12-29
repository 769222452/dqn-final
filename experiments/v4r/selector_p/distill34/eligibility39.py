"""Which held student states were reached, and which could activate the physical prior?
Original outcomes are only for retrospective strata. They are not arguments to the rule.
"""
from bench import *
import argparse
import population,compare34 as cp,improve36,improve37,improve38,coast37,rule37, energy35
from learn34 import at
from response34 import variables

def pre(x,z,co):
    info=dict(seed=x['seed'],tile=x['tile'],source=x['source'],direction=x['direction'],pair=x['pair'],
         cause=x['cause'],I=x['I']['hit'],T=x['T']['hit'],D=x['I']['d'],V=x['I']['v'])
    prior=None
    for j in (16,17):
        if j>=len(z):break
        prior=rule37.select(at(z[j]),at(z[j-1]),None,False)
        if prior:break
    info['prior']=prior or 'idle'
    for m,key,j in [(improve36,'low',13),(improve37,'ramp',12),(improve38,'memory',15)]:
        info[key]=int(j<len(z) and m.eligible(at(z[j])))
    for j in (9,12,13,15,16,17,21,24):
        k,a,r,w,d,v=None,None,None,None,None,None
        if j<len(z):
            p=at(z[j])
            k,a,_=variables(p.obs)
            active=1 if j<17 else 2
            r=p.student[active]
            w=p.student[active+3]
            if j>=12:d,v,_,_=coast37.demands(p.obs,co)
        for field,val in (('K',k),('a',a),('r',r),('w',w),('coastD',d),('coastV',v)):
            info[field+str(48*j)]=val
    return info

def summary(rows):
    z=[]
    for pair,rr in cp.by(rows,'pair').items():
        for group,m in [('total',rr)]+list(cp.by(rr,'cause').items()):
            a=dict(pair=pair,cause=group,n=len(m))
            a.update({k:sum(x[k] for x in m)for k in ('low','ramp','memory')})
            a.update({k:sum(x['prior']==k for x in m)for k in ('idle','trim','pace')})
            check(a['idle']+a['trim']+a['pace']==a['n'],'unknown reference')
            a.update(median_D=float(np.median([x['D']for x in m])),median_V=float(np.median([x['V']for x in m])))
            z.append(a)
    return z

def report(g):
    check(g in population.LEARN,'fit only')
    uid,rs=cp.source(g,True)
    roots=cp.sample(g,raw=False)
    co=np.array(improve37.material()['coast']['coef'])
    rows=[]
    for x in roots:
        k=x['seed']+'_I'
        u=unpack(uid,k,rs[k]['sha'])
        check(row(u)['hit']==x['I']['hit'],'baseline')
        rows.append(pre(x,u['decisions'],co))
    out=D/'reports'/('eligibility_'+g)
    stats=summary(rows)
    table(out/'initial.csv',rows)
    table(out/'summary.csv',stats)
    save(out/'source.json',dict(checked=uid,coast=sha((D/'fit37/coast.json').read_bytes()),
        programs={m.__name__:sha(Path(m.__file__).read_bytes()) for m in
                  (improve36,improve37,improve38,coast37,rule37,energy35)},entry=sha(Path(__file__).read_bytes())))
    print(g,'pair/n/idle/ramp/low/memory')
    for r in stats:
        if r['cause']=='total':print(*(r[k]for k in ('pair','n','idle','ramp','low','memory')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=population.LEARN)
    for g in p.parse_args().groups:report(g)
