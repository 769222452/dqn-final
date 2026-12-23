from .policy import *
from math import fsum
SCHEDULE=[(lam,n) for lam in (.10,.25,.50)for n in (48,96,192,336,528,912)]
ACTIONS=[option(l,n)for l,n in SCHEDULE]+[option(w=z)for z in (-.25,.25)]+[option(r=z)for z in (-.25,.25)]
ACTIONS.extend(option(l,n,w)for l,n,w in [(.25,192,.25),(.5,528,.25),(.5,912,.25),(.25,96,-.25)])
DIAG=[(0,option(initial=v)) for v in (.5,1.)]+[(t,option(l,n))for t in (0,192,528) for l in (.10,.25,.5)for n in (96,288,672)]
DIAG.extend([(912,option(w=z))for z in (-.25,.25)]+[(912,option(r=z))for z in (-.25,.25)])
DIAG.extend([(912,option(l,n))for l in (.25,.5)for n in (48,144,288)])
SPEC=dict(schema='relay17/v1',panel='fit',seed=17,gate='first alarm: dD<-26 at 288; dD<-8 at 528; |dD|>4.9 or |dV|>24 at 912',
          base='frozen ARS17',options=ACTIONS,diagnostics=[list(z) for z in DIAG],diagnostic_group='all ARS dev misses only after freezing and evaluating',
          z='nominal drag regularized by the initial shape at each candidate angle, w=0 only',
          policy='five nearest same-clock training alerts by predicted dD/8, dV/22; inverse distance with floor .5; mean advantage >.015',
          exclusions='any training interruption for an option within this clock disqualifies it, no future data',
          accept='hold and dev both gain hits and mean G without more interruptions or violations',test=False)
def score(rows,keys):
    return dict(hits=sum(rows[k]['hit']for k in keys),G=fsum(rows[k]['G']for k in keys)/len(keys),
                fail=[k for k in keys if rows[k]['failed']],violations=[k for k in keys if rows[k]['physical']])
def options():
    return {f'a{i:02}':dict(mode='probe',action=a)for i,a in enumerate(ACTIONS)}
def diagnostic():
    return {f'd{i:02}':dict(mode='forced',start=t,action=a) for i,(t,a) in enumerate(DIAG)}
def summary(k,d,h):
    r=d['row']
    return dict(seed=k,hit=r['hit'],G=r['G'],failed=r['failed'],physical=r['physical_violation'],
                category=r['failure_category'],seconds=r['wall_s'],dd=r['dD_km'],dv=r['dV_mps'],sha256=h,
                active=d['relay']['active'],different=d['relay']['different'],touched=d['relay']['touched'])
def fit(base,probes):
    check(set(base)==set(ids('fit'))and set(probes)==set(options()),'scope')
    heads={}
    for t in TIMES:
        keys=[k for k,b in sorted(base.items())if b['active'] and b['active'][0]==t]
        keep=[m for m in options()if all(not probes[m][k]['failed'] and not probes[m][k]['physical']for k in keys)]
        heads[str(t)]=[]
        if not keep:continue
        for k in keys:
            x=base[k]['active'][1]
            check(all(probes[m][k]['active'][:2]==[t,x]for m in options()),'pre-intervention state')
            heads[str(t)].append([x,[probes[m][k]['G']-base[k]['G']for m in keep],[options()[m]['action']for m in keep]])
    return dict(mode='policy',heads=heads)
def deployment(p,rule,key):
    body=dict(schema='relay17/v1',backbone=p,rule=rule,warning=warning(),run=key,
              files={n:file_sha256(SRC/n)for n in ('policy.py','predictor.py','search.py')})
    check(p['sha256']==PARENT,'parent')
    return dict(**body,sha256=digest(body))
def restore(path,key):
    m=load(path);p=pc.verify_policy(m['backbone'],cfg=c.CFG)
    check(m==deployment(p,m['rule'],key),'checkpoint differs')
    return m
