"""Finite-horizon switching among measured closed-loop continuations.

The reference action is 'wait one more interval and use the later student'.
No transition samples or rewards are transferred to an unobserved option.
"""
from bench import *
import bank37 as bank, value35 as base
SOURCES=bank.SOURCES+('return37',)

# Coefficients define different selection criteria, not different flight rewards.
def settings():
    names=('delayed','hit','loss','teacher','trend','safety','support','wins','floor','cut','limit')
    return {k:dict(zip(names,x)) for k,x in [
        ('direct', (0,.0,.0,.0,.00,.0,.12,0,.03,.15,1.10)),
        ('delayed',(1,.0,.0,.0,.00,.0,.12,0,.03,.15,1.10)),
        ('dual',   (1,.6,1.0,.5,.22,3.,.16,1,.02,.13,.95)),
        ('retain', (1,.6,1.8,.5,.30,5.,.20,1,.05,.17,.81)),
        ('caution',(1,.8,2.8,.6,.40,7.,.25,2,.09,.25,.65))]}

def similarity(x,y):
    d=np.maximum(0.,np.sum(x*x,axis=1)[:,None]+np.sum(y*y,axis=1)-2.*x@y.T)
    return .03+.47*np.exp(-d/5.2)+.50*np.exp(-d/27.)

def moments(r,a):
    z=r['trials'][a];b=r['base']
    check(z['status']=='MEASURED' and z['adv']==z['G']-b['G'],'need measured counterfactual')
    won=int(z['hit']>b['hit']);lost=int(z['hit']<b['hit'])
    hard=int(z['violation']>b['violation'] or z['time']<1200<=b['time'])
    return [z['adv'],won,lost,hard,won*r['teacher']['hit'],lost*r['teacher']['hit'],b['hit'],
          np.arcsinh(b['d']/5.),np.arcsinh(b['v']/25.),np.arcsinh(z['d']/5.),np.arcsinh(z['v']/25.)]

def outcome(r,a):
    z=r['trials'][a] if a else r['base']
    check(z.get('status')!='NOT_REACHED','unobserved continuation')
    return z['G'],z['hit']

def targets(r,a,later,variants):
    y=moments(r,a)
    g,h=outcome(r,a)
    for k,s in variants.items():
        wait=later[k].get(r['seed']) if s['delayed'] else None
        ref,rh=outcome(r,wait)
        y.extend([g-ref,h-rh])
    return y

def neighborhood(c,u):
    near=np.argsort(-c,axis=1,kind='stable')[:,:18]
    w=np.take_along_axis(c,near,axis=1)**3
    q=u[near]
    v=(w[:,:,None]*q).sum(axis=1)/(w.sum(axis=1)[:,None]+1.e-12)
    return np.c_[v,np.max(c,axis=1),np.sum(q[:,:,1],axis=1)]

def score(pred,info,s):
    # Kernel outputs and scores are not calibrated probabilities.
    adv,won,lost,harm,help_t,hurt_t,p_base,d,v,d1,v1,delayed,dh=pred
    obs,wins,losses,hazards,support,count=info
    if support<s['support'] or count<s['wins'] or adv<=s['floor']:return None
    if p_base>s['limit'] and abs(d)<.80 and abs(v)<.80:return None
    risk=max(0.,lost)+losses+.35*max(0.,hurt_t)
    value=delayed+s['hit']*dh+s['teacher']*help_t+s['trend']*obs-s['loss']*risk
    value-=s['safety']*(max(0.,harm)+hazards)
    check(np.isfinite(value),'numeric failure')
    return float(value)

def winner(values,setting):
    best=setting['cut'];selected=None
    for a,pair in sorted(values.items()):
        w=score(*pair,setting)
        if w is not None and w>best:selected,best=a,w
    return selected

def _predict(mat,labels,x,yp):
    c=similarity(x,mat)
    return c@yp,neighborhood(c,labels)

def _regress(mat,y):
    g=similarity(mat,mat)
    alpha=np.linalg.solve(g+.28*np.eye(len(g)),y)
    check(np.isfinite(alpha).all(),'bad fit')
    return alpha

def fold_map(rows):
    idx={}
    for j,_,held in base.folds(rows):
        for r in held:
            check(r['seed']not in idx,'repeated field')
            idx[r['seed']]=j
    check(len(idx)==len(rows),'held-out coverage')
    return idx

def fit(rows,spec,variants,record=None,export=False):
    # Inner fold decisions are never evaluated as the reported out-of-sample result.
    # A completely disjoint outer fold supplies that measurement.
    folds=fold_map(rows)
    later={k:{} for k in variants}
    heads={k:{} for k in variants}
    clock=bank.clock(spec)
    for j in sorted(set(clock.values()),reverse=True):
        available=[r for r in rows if j in r['menu']]
        if not available:continue
        x=np.asarray([r['inputs'][j]for r in available])
        part=np.array([folds[r['seed']] for r in available])
        pred=[{}for r in available]
        common={k:{} for k in variants}
        for a in sorted(name for name,q in clock.items()if q==j):
            ids=np.array([i for i,r in enumerate(available) if a in r['menu'][j] and
                          r['trials'][a]['status']=='MEASURED'],int)
            if len(ids)<10:continue
            y=np.asarray([targets(available[i],a,later,variants) for i in ids],float)
            for f in range(5):
                tr=part[ids]!=f
                test=np.asarray([i for i in np.flatnonzero(part==f) if a in available[i]['menu'][j]],int)
                if int(sum(tr))<10 or len(test)==0:continue
                xx=x[ids[tr]]
                alpha=_regress(xx,y[tr])
                p,info=_predict(xx,y[tr,:4],x[test],alpha)
                for ii,i in enumerate(test):pred[i][a]=(p[ii],info[ii])
            if export:
                A=_regress(x[ids],y)
                for m,k in enumerate(variants):
                    kp=list(range(11))+[11+2*m,12+2*m]
                    common[k][a]=dict(index=ids,neighbors=y[:,:4],alpha=A[:,kp])
        for m,(k,setting) in enumerate(variants.items()):
            kp=list(range(11))+[11+2*m,12+2*m]
            for i,r in enumerate(available):
                raw={a:(p[kp],v) for a,(p,v)in pred[i].items()}
                new=winner(raw,setting)
                s=r['seed'];future=later[k].get(s)
                if record is not None:
                    record.append(dict(variant=k,seed=s,tick=j,held_fold=folds[s],
                         wait=future or 'I',selected=new or 'wait',eligible=len(r['menu'][j]),estimated=len(raw)))
                if new is not None:later[k][s]=new
            if export:
                heads[k][str(j)]=dict(x=x,arms=common[k])
    return heads,later

def encode_heads(h):
    return {j:dict(x=p['x'].tolist(),arms={a:{field:item.tolist()for field,item in b.items()}
            for a,b in p['arms'].items()})for j,p in h.items()}
def as_arrays(h):
    return {int(j):dict(x=np.asarray(p['x']),arms={a:{k:np.asarray(v)for k,v in p0.items()}
           for a,p0 in p['arms'].items()})for j,p in h.items()}

def infer_point(h,x,arms):
    out={}
    c=similarity(x[None,:],h['x'])
    for a in arms:
        if a not in h['arms']:continue
        b=h['arms'][a];w=c[:,b['index']]
        out[a]=(w[0]@b['alpha'],neighborhood(w,b['neighbors'])[0])
    return out
def first(model,r):
    for j,p in sorted(model['heads'].items()):
        if j not in r['menu']:continue
        a=winner(infer_point(p,r['inputs'][j],r['menu'][j]),model['setting'])
        if a:return a
    return None
def actor(model):
    spec=model['spec'];clock=bank.clock(spec);choices=bank.program_table(spec)
    heads=as_arrays(model['heads'])
    co=np.asarray(spec['coast']['coef'])
    def run(history,p):
        a=next((k for _,_,k in history if k),None)
        if a is not None:return choices[a](history,p)
        j=p.tick
        if j not in heads:return p.student,None
        arms=tuple(a for a,i in clock.items() if i==j and bank.enabled(a,p))
        if not arms:return p.student,None
        feature=bank.features(p,history[-1][0],co)
        a=winner(infer_point(heads[j],feature,arms),model['setting'])
        if not a:return p.student,None
        check(a in arms and clock[a]==j,'wrong intervention')
        proposal,evt=choices[a](history,p)
        check(evt==a,'missing event')
        return proposal,evt
    return run
