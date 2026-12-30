"""Fit a return gate over fully measured continuation programs. No teacher features."""
from bench import *
from response34 import variables,level
from student34 import Observation
import options34
from collections import defaultdict

def at(q):
    # Physical limits from the frozen action box. Used to reconstruct features in offline data.
    lo=np.array([.3,.3,.3,0.,0.,0.])
    hi=np.array([.95,.95,.95,1.,1.,1.])
    prev=np.asarray(q['prev'])
    delta=np.asarray([.08,.08,.30,.10,.25,.30])
    check(q['index']>0 and q['action']==q['base'],'need an unchanged student proposal')
    return Observation(q['index'],tuple(q['obs']),tuple(q['base']),tuple(np.maximum(lo,prev-delta)),tuple(np.minimum(hi,prev+delta)))

def features(p,previous):
    # Required change, geometry-adjusted range surplus, recent measured speed change and command history.
    o=p.obs
    k,a,t=variables(o)
    prev=previous.obs
    k0,a0,_=variables(prev)
    b=p.student
    dec=(prev[1]-o[1])*800./48.
    q=.9+.1*o[7]
    r_eff=min(b[2],.95*(1.+.1*o[6]))
    kin=[np.arcsinh(k/4.),np.arcsinh(k/14.),(a-1.)/.38,
         (a-dec)/.55,(k-k0)/10.,(a-a0)/.16,
         np.arcsinh((a-.5)*t/35.),np.arcsinh(((a-.55)*t*t/2000.+k)/8.)]
    state=[(o[12]-1.40)/.12, (o[11]-2.25)/.12,
           (o[0]+1.45)/.45,o[2]*7., (q-.65)/.2,o[9],
           o[6],o[23]*3.,o[16],o[15]*2.,o[13],o[14]/2.]
    act=[(r_eff-.65)/.22,(b[5]-.45)/.28,level(b[5])/2.,
         (b[5]-o[-1])/.12,(b[2]-o[-4])/.16, (b[4]-.1)/.22]
    x=np.clip(kin+state+act,-4.5,4.5)
    check(len(x)==26 and np.isfinite(x).all(),'invalid input')
    return x

def rows_of(run,allowed=options34.DEFAULT):
    check(allowed and set(allowed)<=set(options34.DEFAULT),'exclude diagnostic-only programs')
    uid,rr=verified(run,True)
    plan=read(D/'runs'/run/'plan.json')
    from population import LEARN
    check(plan['group'] in LEARN and not set(plan['aux']['sources'])-set(LEARN),'training only')
    rows=[]
    for x in plan['tasks']:
        b=rr[x['seed']+'_B']
        u=unpack(uid,b['key'],b['sha'])
        decisions=u['decisions']
        a={}
        trials={k:b['trials'][k]for k in allowed}
        for k,r in trials.items():
            j=options34.PROGRAMS[k][0]
            if len(decisions)<=j:
                check(r['status']=='NOT_REACHED','missing status')
                continue
            a[j]=features(at(decisions[j]),at(decisions[j-1])).tolist()
            check(r['status'] in ('MEASURED','UNCHANGED'),'missing branch')
            check((r['status']=='MEASURED' and r['adv']==r['G']-b['G']) or
                (r['status']=='UNCHANGED' and r['adv'] is None and r['G']==b['G']),'invalid advantage')
        rows.append(dict(seed=x['seed'],tile=x['tile'],run=run,obs=a,base={k:v for k,v in b.items()if k!='trials'},trials=trials))
    return rows
def kernel(X,Y):
    d=np.maximum(0.,np.sum(X*X,axis=1)[:,None]+np.sum(Y*Y,axis=1)-2*X@Y.T)
    return .55*np.exp(-d/4.)+.45*np.exp(-d/20.)
def scale():
    return np.asarray([1.,.6,.85,.45,.3,.25,.4,.35]+[.3,.18,.25,.18,.28,.25,.12,.13,.18,.22,.28,.15]+[.5,.62,.5,.35,.25,.2])

def outcomes(b,r):
    return [r['adv'],r['recovered'],r['lost'],r['new_violation'],r['hit'],b['hit'],
            np.arcsinh(b['d']/5.),np.arcsinh(b['v']/25.),
            np.arcsinh(r['d']/5.),np.arcsinh(r['v']/25.),float(r['time']<1200.<=b['time'])]

def train(rows,allowed):
    clock=options34.clocks(allowed)
    check(len(rows)==len({r['seed'] for r in rows}),'repeat task')
    result={}
    for j in sorted(set(clock.values())):
        arms=sorted(k for k in allowed if clock[k]==j)
        sub=[r for r in rows if j in r['obs'] and any(k in r['trials'] and
             r['trials'][k]['status']=='MEASURED' for k in arms)]
        if len(sub)<8:continue
        X=np.array([r['obs'][j] for r in sub])*scale()
        K=kernel(X,X)
        m={}
        for k in arms:
            idx=[t for t,x in enumerate(sub) if k in x['trials'] and x['trials'][k]['status']=='MEASURED']
            if len(idx)<8:continue
            L=K[idx][:,idx]
            Y=np.array([outcomes(sub[t]['base'],sub[t]['trials'][k]) for t in idx])
            beta=np.linalg.solve(L+.18*np.eye(len(idx)),Y)
            m[k]=dict(idx=idx,beta=beta.tolist(),summary=Y[:,:4].tolist())
        result[str(j)]=dict(X=X.tolist(),heads=m)
    return result

def scores(predictor,f):
    X=np.asarray(predictor['X'])
    sim=kernel((f*scale())[None,:],X)[0]
    out={}
    for k,model in predictor['heads'].items():
        w=sim[model['idx']]
        y=w@np.asarray(model['beta'])
        z=np.asarray(model['summary'])
        nearest=np.argsort(-w,kind='stable')[:12]
        g=w[nearest]**2
        q=(g@z[nearest])/(g.sum()+1.e-8)
        val,win,loss,unsafe,alt,base,bD,bV,aD,aV,early=y
        m1,m2=max(abs(bD),abs(bV)),max(abs(aD),abs(aV))
        out[k]=dict(adv=float(val),up=float(win),lose=float(loss),unsafe=float(max(unsafe,early)),
                    local=float(q[0]),local_loss=float(q[2]),n=float(w.max()),
                    potential=float(m1-m2),risk=float(m1),
                    net=float(alt-base),benefits=int(np.sum(z[nearest,1])),
                    harms=int(np.sum(z[nearest,2]+z[nearest,3])))
    return out

def select(values,c):
    top=None
    best=c['minimum']
    for k,y in sorted(values.items()):
        if y['n']<c['similarity'] or y['benefits']<c['wins']:continue
        if y['risk']<c['risk']:continue
        v=(y['adv']+c['net']*y['net']+c['local']*y['local']+c['aux']*np.clip(y['potential'],-1.,1.)-
          c['retain']*(max(0.,y['lose'])+max(0.,y['local_loss']))-
          3.*max(0.,y['unsafe']))
        if v>best:top,best=k,v
    return top
def settings():
    return {name:dict(zip(['minimum','similarity','wins','risk','net','local','aux','retain'],values))for name,values in
        [('return',(.10,.15,0,0.,0.,0.,0.,0.)),
         ('local',(.12,.30,1,.5,.3,.7,.2,.65)),
         ('retention',(.18,.35,2,.74,.5,.5,.3,1.)),
         ('protect',(.26,.43,2,.85,.65,.5,.2,1.5))]}

def actor(model):
    policies={k:options34.fixed(k,model['aux']) for k in model['arms']}
    def run(hist,p):
        previous=next((evt for q,a,evt in hist if evt),None)
        if previous is not None:
            return policies[previous](hist,p)
        head=model['heads'].get(str(p.tick))
        if not head:return p.student,None
        values=scores(head,features(p,hist[-1][0]))
        k=select(values,model['setting'])
        if k is None:return p.student,None
        a,evt=policies[k](hist,p)
        check(evt==k,'wrong control program')
        return a,evt
    return run
