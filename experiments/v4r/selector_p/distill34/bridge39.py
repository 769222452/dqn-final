"""Strong observable comparator and residual selection over the same action bank.

Does selecting a different program improve on a rule that already knows how
to protect speed, schedule braking and preserve the next request's headroom?
All scoring inputs below come from the accepted P student and its own history.
"""
from bench import *
import argparse
from learn34 import at
from response34 import variables
import bank37 as bank, improve37, improve38, coast37, rule37, value35, select35
import contrast39 as cv, evaluate34, return37 as kernel, population
SOURCES=cv.SOURCES+('bridge39',)

def reference(p,last,coef,scope):
    check(scope in ('narrow','wide'),'scope')
    j=p.tick
    if j==12 and improve37.eligible(p):
        d,v,_,_=coast37.demands(p.obs,coef)
        if scope=='wide' and v<-7. and d<=8.:return 'catch'
        return rule37.select(p,last,coef,True)
    if j==15 and improve38.eligible(p):
        k,_,_=variables(p.obs)
        if p.student[1]>=.90 and k<-12.:return 'nominal'
    return rule37.select(p,last,coef,False)

def encode(x,now):
    # Local rule indicators at this instant only. Never encode fallback(r,j).
    return np.r_[x,float(now=='nominal')*.85,float(now=='catch')*.85]

def load(groups,scope):
    spec,rows,ids=bank.build(groups,True,True)
    co=np.asarray(spec['coast']['coef'])
    data={r['seed']:r for r in rows}
    for g in groups:
        uid,rr=verified(g,True)
        for item in population.cases(g):
            s=item['seed'];k=s+'_I'
            q=unpack(uid,k,rr[k]['sha'])['decisions']
            r=data[s];r['reference']={}
            for j,arms in r['menu'].items():
                a=reference(at(q[j]),at(q[j-1]),co,scope)
                if a:
                    check(a in arms,'no physical measurement for the fallback')
                    r['reference'][j]=a
                r['inputs'][j]=encode(r['inputs'][j],a)
    return spec,rows,ids

def agnostic(scores,now):
    # The fixed rule can win a comparison even when its input region is
    # poorly covered by reward regression. Keep it unless there is evidence
    # of a collision with previously successful tasks.
    base=cv.settings()['screened']
    choice=cv.infer(scores,now,base)
    if choice or not now:return choice
    if now not in scores:return now
    value,delta,harm,protected,credible,count=cv.scores(scores[now],base)
    if harm or value<-.08:return None
    return now

def settings():
    return ('rule','increment','veto','screened','evidence')

def decide(head,x,arms,now,key):
    if key=='rule':return now
    estimate=cv.measure(head,cv.features(x,now),arms)
    if key=='veto':return agnostic(estimate,now)
    cfg=cv.settings()['prior' if key=='increment' else key]
    return cv.infer(estimate,now,cfg)

def offline(heads,r,key):
    for j,arms in sorted(r['menu'].items()):
        a=decide(heads.get(j),r['inputs'][j],arms,r['reference'].get(j),key)
        if a:
            check(a in arms,'cannot dispatch')
            return a
    return None

def actor(model):
    spec=model['spec']
    heads=kernel.as_arrays(model['heads'])
    programs=bank.program_table(spec);clock=bank.clock(spec)
    co=np.asarray(spec['coast']['coef'])
    key=model['algorithm']
    check(key in settings(),'algorithm')
    def act(hist,p):
        chosen=next((a for _,_,a in hist if a),None)
        if chosen:return programs[chosen](hist,p)
        j=p.tick
        arms=[a for a,i in clock.items()if i==j and bank.enabled(a,p)]
        if not arms:return p.student,None
        last=hist[-1][0]
        now=reference(p,last,co,model['scope'])
        check(not now or now in arms,'unavailable default')
        x=None if key=='rule' else encode(bank.features(p,last,co),now)
        choice=decide(heads.get(j),x,arms,now,key)
        if not choice:return p.student,None
        check(choice in arms,'support')
        y,event=programs[choice](hist,p)
        check(event==choice,'missing program')
        return y,event
    return act

def compare(rows):
    out=[]
    for j,train,test in value35.folds(rows):
        check(not {r['tile']for r in train}&{r['tile']for r in test},'outer leakage')
        heads=cv.fit(train)
        for q in test:
            for key in settings():
                a=offline(heads,q,key)
                out.append(select35.score(q,key,a,j))
    return out

def run(name,groups,scope,freeze=None):
    check(name!='confirm' and name.isidentifier(),'reserved name')
    spec,rows,ids=load(groups,scope)
    if freeze:
        h={} if freeze=='rule' else cv.fit(rows)
        m=dict(spec=spec,scope=scope,algorithm=freeze,
               heads={str(k):v for k,v in kernel.encode_heads(h).items()})
        z=evaluate34.freeze(name,m,'bridge39',SOURCES,ids,
           dict(scope=scope,method=freeze,n=len(rows),groups=groups,reward_regression=freeze!='rule'))
        print(name,z['policy_sha'])
        return
    x=compare(rows)
    out=D/'reports'/name
    table(out/'crossfit.csv',x)
    stats=select35.summarize(x)
    table(out/'scores.csv',stats)
    for g in groups:
        table(out/(g+'.csv'),select35.summarize([r for r in x if r['run']=='energy_'+g]))
    save(out/'definition.json',dict(code=evaluate34.codebook(SOURCES),source=ids,spec=spec,groups=groups,
        scope=scope,settings=settings(),use='training diagnosis, with a shared auxiliary fit'))
    print(scope,'I/T/J, recovery/lost, T-only captured, dual rescue, S-only loss, shortfall rescue, safety')
    for z in stats: print(*(z[k]for k in ('method','I','T','J','gain','loss','Tgain','both_miss_gain','lostS','short_gain','unsafe','early')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('groups',nargs='+',choices=population.LEARN)
    p.add_argument('--scope',choices=('narrow','wide'),default='narrow')
    p.add_argument('--freeze',choices=settings())
    a=p.parse_args()
    run(a.name,a.groups,a.scope,a.freeze)
