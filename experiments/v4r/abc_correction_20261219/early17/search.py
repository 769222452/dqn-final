"""Precommitted, training-only timing and duration selection for a single seed."""
from .policy import *
from .learning import COLS,SETTINGS,NAMES,RIDGE,fit_model,predict
from math import fsum
TOTAL=120*len(NAMES)+120+3+3*(40+120+120)
SPEC=dict(schema='early17/v1',panel='fit',seed=17,schedules=ACTIONS,regularization=.25,
    base='ARS17',settings=SETTINGS,cols=COLS,ridge=RIDGE,projection='endpoint residual + full raw proposal; distances (8 km,22 m/s)',
    folds='5 by whole fit scenario seed mod 5. Refit the endpoint map inside each fold. ARS17 is fixed, not cross-fitted.',
    policy='first qualified online clock, top predicted return advantage over waiting or never intervening; keep ARS when insufficient',
    exclusions='any training interruption or violation disqualifies that schedule for the fit',
    ranking='no additional interruptions or physical violations, hits then mean original return then fewer losses, declaration order',
    reference='single best full-panel fit schedule (including no intervention) by same ranking',
    repeat=dict(sample_seed=2026122307,fields=[45386000,45386119],targets=60,paired_fields=2),
    accept='hold and dev both gain hits and mean G over ARS with no additional interruptions/violations',
    goal='115/120 on dev strictly exceeds 95%. Replication is reported separately.',test=False)
def options():
    return {m:dict(mode='forced',name=m)for m in ACTIONS}
def score(rows,keys):
    return dict(hits=sum(rows[k]['hit']for k in keys),G=fsum(rows[k]['G']for k in keys)/len(keys),
                fail=[k for k in keys if rows[k]['failed']],violations=[k for k in keys if rows[k]['physical']])
def summary(k,d,h):
    r=d['row']
    return dict(seed=k,hit=r['hit'],G=r['G'],failed=r['failed'],physical=r['physical_violation'],
                category=r['failure_category'],seconds=r['wall_s'],dd=r['dD_km'],dv=r['dV_mps'],sha256=h,
                active=d['relay']['active'],different=d['relay']['different'],touched=d['relay']['touched'])
def assess(data,choices):
    keys=sorted(choices)
    rows={k:data[m][k]for k,m in choices.items()}
    s=score(rows,keys)
    s['loss']=sum(data['base'][k]['hit'] and not rows[k]['hit']for k in keys)
    s['rescued']=sum(not data['base'][k]['hit'] and rows[k]['hit']for k in keys)
    s['picked']=[choices[k]for k in keys]
    return s
def fit(data,traces):
    ks=sorted(ids('fit'))
    check(set(traces)==set(ks) and set(data)==set(NAMES)and all(set(v)==set(ks)for v in data.values()),'coverage')
    fixed={m:assess(data,{k:m for k in ks})for m in NAMES}
    b=fixed['base']
    def rank(r):
        ok=len(r['fail'])<=len(b['fail']) and len(r['violations'])<=len(b['violations'])
        return (ok,r['hits'],r['G'],-r['loss'])
    constant=max(NAMES,key=lambda m:rank(fixed[m]))
    outcomes=[]
    for setting in SETTINGS:
        selected={}
        for fold in range(5):
            train=[k for k in ks if k%5!=fold]
            rule=fit_model(data,traces,train,setting)
            for k in ks:
                if k%5==fold:selected[k]=predict(rule,traces[k])
        outcomes.append(dict(setting=setting,**assess(data,selected)))
    best=max(range(len(outcomes)),key=lambda i:rank(outcomes[i]))
    check(rank(outcomes[best])[0],'no safe OOF selector')
    final=fit_model(data,traces,ks,SETTINGS[best])
    use={k:predict(final,traces[k])for k in ks}
    return final,dict(fit=ks,cv=outcomes,chosen=best,constant=constant,fixed=fixed,train=assess(data,use))
def deployment(p,rule,key):
    body=dict(schema='early17/v1',backbone=p,rule=rule,run=key,training=digest(load(ROOT/'selection.json')),
              files={n:file_sha256(SRC/n)for n in ('policy.py','learning.py','search.py')})
    check(p['sha256']==PARENT,'parent')
    return dict(**body,sha256=digest(body))
def restore(path,key):
    m=load(path);p=pc.verify_policy(m['backbone'],cfg=c.CFG)
    check(m==deployment(p,m['rule'],key),'checkpoint differs')
    return m
