"""Descriptive diagnostics for the frozen correction head, never part of the online decision."""
import csv
from itertools import combinations
import numpy as np
from pilot import D,B,read,sha,enc,check,save,lock
from audit import table,signed
from value import CLOCKS
def actor():
    h=lock.verify_profile()['model']
    model=read(B/'study/models'/(h+'.json'))
    check(model['sha256']==h,'actor drift')
    return model
def gradient(model,r):
    """Per-example normalized imitation loss. Same sigmoid coordinates as adaptive17.learn."""
    o=np.asarray(r['obs'])
    prev=o[-6:]
    delta=np.asarray(model['delta'])
    z=(o-model['obs_mean'])/model['obs_std']
    pars=[np.asarray(x) for x in model['correction_head']]
    h1=np.tanh(z@pars[0]+pars[1])
    h2=np.tanh(h1@pars[2]+pars[3])
    a=h2@pars[4]+pars[5]
    s=1/(1+np.exp(-a))
    command=np.clip(prev+delta*(2*s-1),*model['bounds'])
    check(np.allclose(command,r['base'],atol=1e-12,rtol=0.),'student correction mismatch')
    target=(np.asarray(r['target'])-prev+delta)/(2*delta)
    check(np.all((target>=-1e-10)&(target<=1+1e-10)),'training box')
    g=2*(s-target)*s*(1-s)/6
    g2=(g@pars[4].T)*(1-h2*h2)
    g1=(g2@pars[2].T)*(1-h1*h1)
    grads=[np.outer(z,g1),g1,np.outer(h1,g2),g2,np.outer(h2,g),g]
    # Independent central difference along normalized full gradient.
    norm=np.sqrt(sum((x*x).sum() for x in grads))
    check(norm>0,'zero gradient')
    def objective(t):
        w=[p+t*g/norm for p,g in zip(pars,grads)]
        b=np.tanh(np.tanh(z@w[0]+w[1])@w[2]+w[3])
        return ((1/(1+np.exp(-(b@w[4]+w[5])))-target)**2).mean()
    error=abs((objective(1e-6)-objective(-1e-6))/2e-6-norm)
    check(error<1e-7,'finite difference')
    return np.concatenate([x.ravel() for x in grads]),error
def gradients(labels):
    net=actor()
    items=[r for r in labels if r['observed']]
    g=[gradient(net,r) for r in items]
    rows=[]
    for (i,a),(j,b) in combinations(enumerate(items),2):
        if a['seed']==b['seed']:continue
        u,w=g[i][0],g[j][0]
        rows.append(dict(seed1=a['seed'],seed2=b['seed'],clock1=a['clock_s'],clock2=b['clock_s'],
             group1=a['before']['group'],group2=b['before']['group'],
             gain1=signed(a['adv']),gain2=signed(b['adv']),loss1=int(a['lost']),loss2=int(b['lost']),
             cosine=float(u@w/(np.linalg.norm(u)*np.linalg.norm(w)))))
    table('gradient_pairs.csv',rows)
    print('gradient finite difference max error',max(x[1] for x in g))
    out=[]
    def compare(name,fn):
        samples=[r for r in rows if fn(r)]
        x=[r['cosine'] for r in samples]
        neg=sum(k<0 for k in x)
        out.append(dict(pair=name,pairs=len(x),negative=neg,positive=len(x)-neg,
              median=float(np.median(x)) if x else None,mean=float(np.mean(x)) if x else None))
    for t in [0,48,576,816]:
        def keep(r):return not t or r['clock1']==r['clock2']==t
        compare(f'{t}_short_long_all',lambda r:keep(r) and {r['group1'],r['group2']}=={'short','long'})
        compare(f'{t}_short_long_good',lambda r:keep(r) and {r['group1'],r['group2']}=={'short','long'} and min(r['gain1'],r['gain2'])==1)
        compare(f'{t}_benefit_vs_loss',lambda r:keep(r) and (r['gain1']==1 and r['loss2'] or r['gain2']==1 and r['loss1']))
        compare(f'{t}_short_short_all',lambda r:keep(r) and r['group1']==r['group2']=='short')
        compare(f'{t}_long_long_all',lambda r:keep(r) and r['group1']==r['group2']=='long')
    table('gradients.csv',out)
    save(D/'derivative_check.json',enc(dict(examples=len(g),max_error=max(x[1] for x in g))))
def forecast():
    with (D/'forecast.csv').open(encoding='utf-8-sig') as src:allrows=list(csv.DictReader(src))
    with (D/'history120.csv').open(encoding='utf-8-sig') as src:past={r['seed']:r for r in csv.DictReader(src)}
    with (D/'baseline.csv').open(encoding='utf-8-sig') as src:stress={r['seed']:r for r in csv.DictReader(src)}
    out=[]
    for pop,keys in [('history',past),('stress',stress)]:
        for t in ('48','576','816'):
            for group in ('all','short','long','edge','inside'):
                sub=[r for r in allrows if r['seed'] in keys and r['clock']==t and (group=='all' or r['group']==group)]
                for method in ('raw','pred'):
                    use=[r for r in sub if method=='pred' or float(r['valid'])==1]
                    if not use:continue
                    d,v,u,w=np.array([[float(r[h]) for h in ('d','v',method+'D',method+'V')] for r in use]).T
                    out.append(dict(pop=pop,clock=t,group=group,method=method,n=len(sub),valid=len(use),
                             MAE_D=float(abs(u-d).mean()),MAE_V=float(abs(w-v).mean()),
                             sign_correct=int(((d*u)>0).sum()),predicted_short=int((u< -5).sum()),
                             predicted_long=int((u>5).sum()),predicted_hit=int(((abs(u)<=5)&(abs(w)<=25)).sum())))
    table('forecast_stats.csv',out)
def actions(labels):
    out=[]
    for t in [48,576,816]:
        for k in ('all','short','long','edge','inside'):
            sub=[r for r in labels if r['clock_s']==t and (k=='all' or r['before']['group']==k)]
            measured=[r for r in sub if r['observed']]
            out.append(dict(clock=t,group=k,n=len(sub),observed=len(measured),
                positive=sum(signed(r['adv'])==1 for r in measured),zero=sum(signed(r['adv'])==0 for r in measured),
                negative=sum(signed(r['adv'])<0 for r in measured),
                win=sum(r['before']['hit']<r['after']['hit'] for r in sub),loss=sum(r['lost'] for r in sub),
                acted=sum(r['act_s'] is not None for r in sub),
                late=sum(r['act_s'] is not None and r['act_s']>=t+48 for r in sub),
                mean_adv=float(np.mean([r['adv'] for r in measured])) if measured else None))
    table('clock_stats.csv',out)
if __name__=='__main__':
    labels=read(D/'labels.json')
    gradients(labels)
    forecast()
    actions(labels)
