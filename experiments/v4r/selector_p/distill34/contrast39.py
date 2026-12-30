"""Learn the incremental return over a *causal physical fallback*, not just over inaction.

This module never looks up the teacher at deployment.  Each comparison uses
two observed closed-loop continuations of exactly the same student history.
We train on the recorded plant returns.  Support bounds and penalties define
a selection rule only.  They never change the flight score or tolerance.
"""
from bench import *
from learn34 import at
from collections import defaultdict
import population, bank37 as bank, return37 as kernel, rule37, value35, select35, evaluate34
import argparse
SOURCES=kernel.SOURCES+('rule37','contrast39')

def settings():
    keys=('loss','floor','guard','trust','min_support','needs')
    # trust controls whether to use the physical fallback without local wins.
    return {k:dict(zip(keys,v)) for k,v in (
        ('prior',   (1.5,.10,False,True, .12,1)),
        ('screened',(2.3,.12,True, True, .15,1)),
        ('cautious',(3.5,.19,True, True, .18,2)),
        ('evidence',(3.5,.16,True, False,.18,1)))}

def rule(p,prev):
    return rule37.select(p,prev,None,False)

def attach(rows,groups):
    data={r['seed']:r for r in rows}
    for g in groups:
        check(g in population.LEARN,'training only')
        uid,rr=verified(g,True)
        for item in population.cases(g):
            s=item['seed'];key=s+'_I'
            x=unpack(uid,key,rr[key]['sha'])
            r=data[s]
            points=x['decisions']
            r['reference']={}
            for j in (16,17):
                if j>=len(points):continue
                sel=rule(at(points[j]),at(points[j-1]))
                if sel:
                    check(sel in r['menu'][j],'fallback action is not covered')
                    r['reference'][j]=sel
    check(all('reference'in r for r in rows),'missing baseline rollout')

def fallback(r,j):
    # The future reference is a training target. Only the present-time rule
    # is passed to infer(), exactly as for any new observation at deployment.
    return next((a for i,a in sorted(r['reference'].items())if i>=j),None)

def targets(r,j,a):
    z=r['trials'][a];b=r['base'];teacher=r['teacher']['hit']
    check(a in r['menu'][j] and z['status']=='MEASURED','missing physical intervention')
    comp=fallback(r,j)
    ref=r['trials'][comp] if comp else b
    check(ref.get('status')!='NOT_REACHED','missing reference')
    if ref.get('status')=='UNCHANGED':
        check((b['G'],b['hit'])==(ref['G'],ref['hit']) and ref['adv'] is None,'invalid no-op')
        ref=b
    check(z['G']-b['G']==z['adv'],'reward provenance')
    win=z['hit']>b['hit'];lose=z['hit']<b['hit']
    plus=z['hit']>ref['hit'];minus=z['hit']<ref['hit']
    new=int(z['violation']>b['violation'] or z['time']<1200<=b['time'])
    return np.asarray([z['adv'],win,lose,new,z['G']-ref['G'],plus,minus,teacher*plus,
            teacher*minus,teacher*win,b['hit'],np.arcsinh(b['d']/5.),np.arcsinh(b['v']/25.)],float)

def features(x,now):
    # No inputs identify a scenario, a fold, the teacher outcome or a future decision.
    return np.r_[x, .85*int(now=='pace'),.85*int(now=='trim')]

def fit(rows):
    check(len(rows)==len({r['seed']for r in rows}) and len(rows)>0,'task list')
    heads={}
    for j in sorted({i for r in rows for i in r['menu']}):
        sub=[r for r in rows if j in r['menu']]
        x=np.asarray([features(r['inputs'][j],r['reference'].get(j))for r in sub])
        g=kernel.similarity(x,x)
        out={}
        for a in sorted({o for r in sub for o in r['menu'][j]}):
            ids=np.array([n for n,r in enumerate(sub)if a in r['menu'][j]
                  and r['trials'][a]['status']=='MEASURED'],int)
            if len(ids)<10:continue
            y=np.stack([targets(sub[n],j,a)for n in ids])
            alpha=np.linalg.solve(g[np.ix_(ids,ids)]+.28*np.eye(len(ids)),y)
            check(np.isfinite(alpha).all(),'singular fit')
            out[a]=dict(index=ids,alpha=alpha,neighbors=y[:,:7])
        if out:heads[j]=dict(x=x,arms=out)
    return heads

def measure(head,x,arms):
    if not head:return {}
    s=kernel.similarity(x[None,:],head['x'])[0]
    pred={}
    for a in arms:
        if a not in head['arms']:continue
        p=head['arms'][a];v=s[p['index']]
        ind=np.argsort(-v,kind='stable')[:18]
        w=v[ind]**3
        y=p['neighbors'][ind]
        mean=w@y/(w.sum()+1.e-12)
        pred[a]=(v@p['alpha'],mean,float(max(v)),float(y[:,1].sum()),float(y[:,5].sum()))
    return pred

def scores(pr,s):
    p,u,sup,hits,better=pr
    g,win,lose,harm,diff,plus,minus,tp,tm,tw,b,bd,bv=p
    balance=s['loss']*(max(0.,lose)+u[2])
    safety=6.*(max(0.,harm)+u[3])
    base=g+.60*win+.45*tw+.22*u[0]-balance-safety
    improvement=(diff+.62*plus+.45*tp+.22*u[4]-
        .60*s['loss']*(max(0.,minus)+u[6]+.25*max(0.,tm))-safety)
    unsafe=bool(safety>.24 or (balance>.33 and (base<.04 or b>.48)))
    supported=bool(sup>=s['min_support'] and hits>=s['needs'])
    protected=(s['guard'] and b>.82 and abs(bd)<.83 and abs(bv)<.83)
    credible=bool(supported and not protected and not unsafe and g>0 and base>s['floor'])
    return base,improvement,unsafe,protected,credible,better

def infer(values,now,s):
    # With sparse support, keep the original student. The unguarded prior
    # differs only for the two fully exposed late fallback options.
    fav=None;best=s['floor']
    for a,pr in sorted(values.items()):
        base,diff,harm,protect,credible,better=scores(pr,s)
        if a==now:continue
        # Require evidence of improvement over *both* the original student
        # and the scheduled physical continuation.
        if credible and better>=s['needs'] and min(diff,base)>best:
            best=min(diff,base);fav=a
    if fav:return fav
    if not now:return None
    if not s['guard'] and s['trust']:return now
    if now not in values:return None
    base,_,harm,protect,credible,_=scores(values[now],s)
    if harm or protect:return None
    if s['trust'] and base>-.10:return now
    return now if credible else None

def choose_offline(heads,r,st):
    for j,arms in sorted(r['menu'].items()):
        now=r['reference'].get(j)
        x=features(r['inputs'][j],now)
        a=infer(measure(heads.get(j),x,arms),now,st)
        if a:
            check(a in arms,'ineligible')
            return a
    return None

def actor(model):
    spec=model['spec'];st=model['setting']
    heads=kernel.as_arrays(model['heads'])
    programs=bank.program_table(spec);clock=bank.clock(spec)
    co=np.asarray(spec['coast']['coef'])
    def act(hist,p):
        found=next((a for _,_,a in hist if a),None)
        if found:return programs[found](hist,p)
        j=p.tick
        if j not in heads and j not in (16,17):return p.student,None
        arms=[a for a,k in clock.items() if j==k and bank.enabled(a,p)]
        if not arms:return p.student,None
        prev=hist[-1][0]
        now=rule(p,prev)
        x=features(bank.features(p,prev,co),now)
        a=infer(measure(heads.get(j),x,arms),now,st)
        if not a:return p.student,None
        check(a in arms and clock[a]==j,'bad arm')
        y,tag=programs[a](hist,p)
        check(a==tag,'incorrect program')
        return y,tag
    return act

def compare(spec,rows):
    out=[]
    for f,train,held in value35.folds(rows):
        check(not {r['tile']for r in train}&{r['tile']for r in held},'overlap')
        h=fit(train)
        for r in held:
            out.append(select35.score(r,'simple_late',fallback(r,0),f))
            for m,st in settings().items():
                a=choose_offline(h,r,st)
                out.append(select35.score(r,m,a,f))
    return out

def run(name,groups,ramp,memory,freeze=None):
    check(name!='confirm' and name.isidentifier(),'name')
    spec,rows,ids=bank.build(groups,ramp,memory)
    attach(rows,groups)
    if freeze:
        h=fit(rows)
        heads=kernel.encode_heads(h)
        # JSON round-trips turn integer keys into strings. Make that explicit.
        heads={str(k):v for k,v in heads.items()}
        beta=dict(spec=spec,setting=settings()[freeze],heads=heads)
        z=evaluate34.freeze(name,beta,'contrast39',SOURCES,ids,
            dict(method=freeze,groups=groups,ramp=ramp,memory=memory,n=len(rows)))
        print('frozen',name,z['policy_sha'])
        return
    folder=D/'reports'/name
    x=compare(spec,rows)
    table(folder/'crossfit.csv',x)
    summary=select35.summarize(x)
    table(folder/'scores.csv',summary)
    for g in groups:
        table(folder/(g+'.csv'),select35.summarize([r for r in x if r['run']=='energy_'+g]))
    save(folder/'definition.json',dict(binding=evaluate34.codebook(SOURCES),source=ids,ramp=ramp,
        memory=memory,settings=settings(),spec=spec,scope='whole-tile CV, shared auxiliary model'))
    print('method I T J gain loss T-gains both-miss gains lost-S short gains unsafe early')
    for r in summary:
        print(*(r[k]for k in ('method','I','T','J','gain','loss','Tgain','both_miss_gain','lostS','short_gain','unsafe','early')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('groups',nargs='+',choices=population.LEARN)
    p.add_argument('--no-ramp',action='store_true')
    p.add_argument('--memory',action='store_true')
    p.add_argument('--freeze',choices=tuple(settings()))
    a=p.parse_args()
    run(a.name,a.groups,not a.no_ramp,a.memory,a.freeze)
