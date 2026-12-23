"""Single intervention, fitted stopping rules. Only observation and retained ARS proposal are available online."""
import numpy as np

WINDOWS = {0:(96,288,672,912,1200),48:(288,672,912),96:(288,672,912),
           192:(288,672,768,1008),384:(288,672),528:(96,288,672),912:(96,288)}
TIMES=list(WINDOWS)
ACTIONS={f'a{i:02}':[t,n] for i,(t,n) in enumerate((t,n) for t in TIMES for n in WINDOWS[t])}
NAMES=['base',*ACTIONS]
FIT_FIELDS={'early17':range(45312000,45312120),'adaptive17':range(49200000,49200120)}
COLS=[0,1,2,4,5,6,7,8,9,11,12,13,14,15,16,23,25]
RIDGE=10.
# A positive mean return gain is always required. When choosing to wait, re-evaluate on the next untreated observation.
SETTINGS=[dict(k=k,wait=wait,threshold=h)
          for wait in (True,False) for k in (12,32,6) for h in (.01,.04)]
def require(q,msg):
    if not q:raise ValueError(msg)
def features(t,o,u):
    o=np.asarray(o,float);u=np.asarray(u,float)
    require(t in TIMES and o.shape==(30,) and u.shape==(6,) and np.isfinite(o).all() and np.isfinite(u).all(),'feature dimension')
    require(abs(o[3]-t/1200.)<1.e-9 and o[17]==0 and o[18]==1,'stale or wrong time')
    return np.r_[o[COLS],u]

def projection(X,Y):
    mu=X.mean(0);sd=np.maximum(X.std(0),1e-6)
    a=(X-mu)/sd
    residual=Y-100*X[:,11:13]
    bias=residual.mean(0)
    b=np.linalg.solve(a.T@a + np.eye(a.shape[1])*RIDGE,a.T@(residual-bias))
    out=100*X[:,11:13]+a@b+bias
    require(np.isfinite(out).all(),'endpoint fit')
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=b.tolist(),bias=bias.tolist(),pool=out.tolist())

def infer(rule,t,obs,proposal):
    tkey=str(int(t))
    head=rule['heads'][tkey]
    if not head['names']:return 'base',None
    x=features(t,obs,proposal)
    z=(x-head['mu'])/head['sd']
    f=100*x[11:13]+z@np.asarray(head['coef'])+head['bias']
    dist=np.sum(((np.asarray(head['pool'])-f)/[8.,22.])**2,axis=1)
    j=np.argsort(dist,kind='stable')[:rule['setting']['k']]
    w=1./(.5+dist[j]);w/=w.sum()
    gain=w@np.asarray(head['gain'])[j]
    require(np.isfinite(f).all() and np.isfinite(gain).all(),'prediction')
    # Keep the do-nothing option, including after an exact tie.
    i=int(gain.argmax())
    if gain[i]<=rule['setting']['threshold']:return 'base',None
    return head['names'][i],f.tolist()

def predict(rule,trace):
    if rule.get('mode')=='base':return 'base'
    for t in TIMES:
        if t//48>=len(trace):break
        clock,o,u=trace[t//48]
        require(clock==t,'trace misalignment')
        if o[17]!=0 or o[18]!=1:continue
        name,_=infer(rule,t,o,u)
        if name!='base':return name
    return 'base'

def fit_model(data,traces,keys,setting,*,panel='early17'):
    # Fit backward in time. Compare stopping now to the realized return of continuing with the
    # later rule. Each continuation estimate excludes the current row from the local return table.
    keys=sorted(keys)
    require(panel in FIT_FIELDS and len(keys)==len(set(keys)) and len(keys)>=2 and
            all(type(k) is int and k in FIT_FIELDS[panel] for k in keys),'fit scope')
    require(set(data)==set(NAMES) and all(set(keys)<=set(a) for a in data.values()),'missing rollout')
    returns=np.asarray([[data[m][k]['G']for m in NAMES]for k in keys],float)
    require(np.isfinite(returns).all(),'invalid reward')
    continued=returns[:,0].copy()
    rule=dict(mode='learned',setting=setting,heads={})
    for t in reversed(TIMES):
        candidates=[m for m in ACTIONS if ACTIONS[m][0]==t and
                    not any(data[m][k]['failed'] or data[m][k]['physical'] for k in keys)]
        ix=[i for i,k in enumerate(keys) if len(traces[k])>t//48 and not data['base'][k]['failed']
            and traces[k][t//48][1][17:19]==[0.,1.]]
        head=dict(names=[])
        rule['heads'][str(t)]=head
        if not candidates or len(ix)<2:continue
        X=np.stack([features(*traces[keys[i]][t//48])for i in ix])
        Y=np.array([[data['base'][keys[i]][f]for f in ('dd','dv')]for i in ix])
        head.update(projection(X,Y))
        head['names']=candidates
        cols=[NAMES.index(m) for m in candidates]
        scores=returns[np.ix_(ix,cols)]
        gain=scores-continued[ix,None]
        head['gain']=gain.tolist()
        if setting['wait']:
            p=np.asarray(head['pool'])
            dist=np.sum(((p[:,None,:]-p[None,:,:])/[8.,22.])**2,axis=2)
            np.fill_diagonal(dist,np.inf)
            idx=np.argsort(dist,axis=1,kind='stable')[:,:min(len(ix)-1,setting['k'])]
            w=1./(.5+np.take_along_axis(dist,idx,axis=1))
            estimates=np.einsum('nk,nkj->nj',w/w.sum(1,keepdims=True),gain[idx])
            for j,i in enumerate(ix):
                best=int(estimates[j].argmax())
                if estimates[j,best]>setting['threshold']:continued[i]=scores[j,best]
    return rule
