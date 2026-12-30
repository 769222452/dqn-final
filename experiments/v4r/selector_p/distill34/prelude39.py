"""Selective 432 s intervention against a *complete* waiting policy.

The baseline may itself take later actions. These are evaluated on the same
student history and frozen for a given fit. Only measured plant returns
enter the preference calculation. Teacher hits are report-only.
"""
from bench import *
import argparse
import population, sparse39 as sp, advance39 as lead, bridge39 as bridge, bank37 as bank
import evaluate34, select35, value35, return37 as kernel
from learn34 import at

SOURCES=bridge.SOURCES+lead.SOURCES+('prelude39','sparse39')
BASES=('forecast','locked','council','rule','increment','veto','screened','evidence')
METHODS=('wait','low','keep','protect','adaptive')

def menu():
    # Order is fixed. lead_plain is strictly a physical negative control.
    cut=[dict(a_lt=x) for x in (.45,.475,.50,.525,.55,.575)]
    cut+=[dict(v_lt=x) for x in (-40.,-20.,0.,20.,40.)]
    cut+=[dict(d_lt=x) for x in (-5.,0.,5.,10.,15.,20.)]
    cut+=[dict(a_lt=x,d_lt=u)for x in (.475,.50,.525,.55)for u in (5.,15.,25.,35.)]
    cut+=[dict(v_lt=x,d_lt=u)for x in (0.,20.,40.)for u in (0.,10.,20.)]
    # No test uses subsequent pressure, reward, teacher or location identifier.
    return cut

def attach(groups):
    spec,rows,ids=bank.build(groups,True,True)
    by={r['seed']:r for r in rows}
    check(len(by)==len(rows),'duplicate training seed')
    coef=np.asarray(spec['coast']['coef'])
    for g in groups:
        side='advance_'+g
        plan=read(D/'runs'/side/'plan.json')
        check(plan==lead.design(g) and plan['aux']==spec['ramp'],'obsolete early evidence')
        uid,rs=verified(g,True)
        extra=verified(side,True)
        ids[side]=extra[0]
        check(set(extra[1])=={x['seed']+'_B'for x in plan['tasks']},'incomplete early search')
        for x in population.cases(g):
            s=x['seed'];key=s+'_I'
            u=unpack(uid,key,rs[key]['sha'])
            r=by[s];q=u['decisions']
            r['reference']={};r['criteria']={};r['lead']=None
            for j,arms in r['menu'].items():
                p=at(q[j]);prev=at(q[j-1])
                now=bridge.reference(p,prev,coef,'wide')
                if now:
                    check(now in arms,'reference not covered')
                    r['reference'][j]=now
                r['inputs'][j]=bridge.encode(r['inputs'][j],now)
                r['criteria'][j]=sp.point(p,prev,coef)
            ok=(len(q)>lead.START and lead.eligible(at(q[lead.START])))
            check(ok==(s+'_B' in extra[1]),'support mismatch')
            if ok:
                bank.verify_extra(x,u,s+'_B',r,extra,lead)
                r['lead']=sp.point(at(q[lead.START]),at(q[lead.START-1]),coef)
                if 'catch' in r['trials']:
                    left=r['trials']['lead_plain'];right=r['trials']['catch']
                    check(all(left[k]==right[k]for k in ('hit','G','d','v','margin','time','violation')),
                          'same continuation, changed outcome')
    return spec,rows,ids

def learn_base(rows,which,heads=None):
    check(which in BASES,'policy family')
    if which in ('forecast','locked','council'):
        if which=='forecast':m=dict(rules=[sp.fixed()],votes=1)
        elif which=='locked':m=dict(rules=[sp.fit(rows,True)[0]],votes=1)
        else:m=dict(rules=[sp.fit(tr,True)[0]for k,tr,te in value35.folds(rows)],votes=3)
        return m,lambda r:sp.predict(m,r)
    if which=='rule':heads={}
    elif heads is None:heads=bridge.cv.fit(rows)
    m=dict(algorithm=which,scope='wide',heads={str(k):v for k,v in kernel.encode_heads(heads).items()})
    return m,lambda r:bridge.offline(heads,r,which)

def apply_rules(rules,x):
    if x is None:return None
    for a in rules:
        if sp.applies(x,a['limits']):return a['arm']
    return None

def score_array(difference,trigger,protect):
    # Paired returns against waiting, switching losses against both original
    # and waiting policies, uncertainty penalty across complete task cells.
    a=difference
    active=trigger.astype(float)
    wins=active@a['win']
    losses=active@a['loss']
    danger=active@a['danger']
    prior=active@a['prior']
    saved=active@a['restore']
    tile=active@a['return']
    count=(tile>1.e-8).sum(axis=1)
    v=tile.sum(axis=1)-.60*np.linalg.norm(tile,axis=1)-1.5*losses+.6*saved
    v-=.015*active.sum(axis=1)
    feasible=(danger==0)&(prior==0)&(wins>=2)&(count>=2)&(v>0)
    feasible&=((losses==0) if protect else (wins>=5*losses))
    return np.where(feasible,v,-np.inf)

def prepare(z,wait,a):
    count=Counter(r['tile']for r in z)
    labels=sorted(count);m=np.array([[float(r['tile']==k) for k in labels]for r in z])
    m/=np.sqrt(m.sum(axis=0))
    m*=len(z)/m.sum()
    d=[];w=[];l=[];p=[];b=[];f=[]
    for r in z:
        base=r['base'];v=sp.outcome(r,wait[r['seed']]);q=sp.outcome(r,a)
        d.append(q['G']-v['G'])
        w.append(int(q['hit']>v['hit']))
        l.append(int(q['hit']<v['hit']))
        p.append(int(q['hit']<base['hit']))
        f.append(int(q['hit']>v['hit'] and base['hit']))
        risk=sp.delta(r,a)[2] or q['violation']>v['violation'] or q['time']<1200<=v['time'] or (
            q['reason'] in sp.REJECT and v['reason'] not in sp.REJECT)
        b.append(int(risk))
    return dict(win=np.array(w),loss=np.array(l),prior=np.array(p),danger=np.array(b),restore=np.array(f),
                **{'return':np.array(d)[:,None]*m})

def fit_rules(rows,wait):
    z=[r for r in rows if r['lead'] is not None]
    out={'wait':[],'low':[sp.node('lead_high',a_lt=.475)]}
    audit={}
    if not z:
        # No support. Disable every early choice, even the unlearned comparator.
        return {k:[] for k in METHODS},audit
    cuts=menu()
    tests=np.array([[sp.applies(r['lead'],c) for r in z]for c in cuts],bool)
    kernels={a:prepare(z,wait,a) for a in lead.ARMS if a!='lead_plain'}
    for name in ('keep','protect','adaptive'):
        retained=np.zeros(len(z),bool);steps=[];stats=[]
        for j in range(1 if name=='keep'else 2):
            masks=tests&~retained[None,:]
            best=0.;rec=None
            for a,data in kernels.items():
                score=score_array(data,masks,name!='adaptive')
                i=int(np.argmax(score))
                if score[i]>best+1.e-9:best=float(score[i]);rec=(a,i)
            if rec is None:break
            a,i=rec
            chosen=masks[i];steps.append(sp.node(a,**cuts[i]))
            stats.append(dict(arm=a,cut=cuts[i],merit=best,n=int(chosen.sum()),**{
               k:int(kernels[a][k][chosen].sum())for k in ('win','loss','prior','danger','restore')}))
            retained|=chosen
        out[name]=steps;audit[name]=stats
    return out,audit

def actor(m):
    spec=m['spec']
    ordinary=sp.actor if m['base'] in ('forecast','locked','council') else bridge.actor
    later=ordinary(dict(spec=spec,**m['fallback']))
    options={a:lead.program(a,spec['ramp'])for a in lead.ARMS}
    check(all(x['arm'] in options and x['arm']!='lead_plain' for x in m['rules']),'unknown early arm')
    coef=np.asarray(spec['coast']['coef'])
    def act(hist,p):
        if p.tick==lead.START and lead.eligible(p):
            a=apply_rules(m['rules'],sp.point(p,hist[-1][0],coef))
            if a:return options[a](hist,p)
        if p.tick>lead.START:
            a=hist[lead.START][2]
            if a in options:return options[a](hist,p)
        return later(hist,p)
    return act

def paired(rows,choose):
    return {r['seed']:choose(r)for r in rows}

def score(rows,test,which,fold,heads):
    _,choose=learn_base(rows,which,heads)
    rules,stats=fit_rules(rows,paired(rows,choose))
    out=[]
    for r in test:
        wait=choose(r)
        ref=sp.outcome(r,wait)
        for k in METHODS:
            arm=apply_rules(rules[k],r['lead'])
            a=arm or wait
            q=select35.score(r,which+'_'+k,a,fold)
            q.update(wait=wait or 'I',ahead=int(arm is not None),
                     gain_wait=int(q['J']>ref['hit']),loss_wait=int(q['J']<ref['hit']),
                     diff_wait=sp.outcome(r,a)['G']-ref['G'])
            out.append(q)
    return out,dict(fold=fold,base=which,rules=rules,fit=stats)

def freeze(name,groups,which,method,spec,rows,ids):
    full,choose=learn_base(rows,which)
    rules,trace=fit_rules(rows,paired(rows,choose))
    m=dict(spec=spec,base=which,fallback=full,rules=rules[method])
    b=evaluate34.freeze(name,m,'prelude39',SOURCES,ids,
       dict(base=which,early_rule=method,n=len(rows),groups=groups,fit=trace.get(method)))
    print(name,b['policy_sha'],rules[method])

def run(name,groups,bases,mode=None):
    check(name.isidentifier() and name!='confirm' and bases and len(set(bases))==len(bases),'identity')
    spec,rows,ids=attach(groups)
    if mode:
        check(len(bases)==1,'freeze a single base')
        return freeze(name,groups,bases[0],mode,spec,rows,ids)
    out=[];trace=[]
    for j,tr,te in value35.folds(rows):
        check(not {r['tile']for r in tr}&{r['tile']for r in te},'leakage')
        heads=bridge.cv.fit(tr) if set(bases)-{'forecast','locked','council','rule'}else None
        for key in bases:
            z,t=score(tr,te,key,j,heads)
            out.extend(z);trace.append(t)
    folder=D/'reports'/name
    table(folder/'crossfit.csv',out)
    def stats(z):
        y=select35.summarize(z)
        for p in y:
            sub=[r for r in z if r['method']==p['method']]
            p.update(**{k:sum(r[k] for r in sub)for k in ('ahead','gain_wait','loss_wait','diff_wait')})
        return y
    table(folder/'scores.csv',stats(out))
    for g in groups:table(folder/(g+'.csv'),stats([r for r in out if r['run']=='energy_'+g]))
    save(folder/'definition.json',dict(code=evaluate34.codebook(SOURCES),groups=groups,ids=ids,
         trace=trace,scope='training diagnosis only, shared auxiliary fits'))
    for r in stats(out):
        print(*(r[k]for k in ('method','J','gain','loss','Tgain','both_miss_gain','short_gain','ahead','gain_wait','loss_wait')))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('groups',nargs='+',choices=population.LEARN)
    parser.add_argument('--bases',nargs='+',choices=BASES,default=['forecast','locked','increment','veto'])
    parser.add_argument('--freeze',choices=METHODS)
    arg=parser.parse_args()
    run(arg.name,arg.groups,arg.bases,arg.freeze)
