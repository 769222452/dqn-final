"""Clock-specific, observable-only choice between retaining P and one executable teacher proposal."""
import numpy as np
from pilot import check

# All regressors receive current observations and already-computed candidate actions.
# No seed, tile, source panel, future states, terminal flags or teacher rollout outcomes.
CLOCKS=(1,12,17)
MODELS=('pooled','stage','penalty','guard','direction','direction_guard')
def features(i,obs,student,teacher=None):
    check(i in CLOCKS and len(obs)==30 and len(student)==6 and obs[18] in (0.,1.) and
          abs(obs[3]-i*48/1200)<1e-10,'invalid decision')
    k=CLOCKS.index(i)
    o=np.asarray(obs,float)
    a=np.asarray(student,float)
    check(np.isfinite(o).all() and np.isfinite(a).all(),'nonfinite input')
    # Split out invalid extrapolations of the legacy predictor.
    x=[*o[[0,1,2,3,4,5,6,7,8,9,11,12]],o[13]*o[18],o[14]*o[18],*o[[15,16,17,18,23]],
       *a,a[k]-o[24+k],a[3+k]-o[27+k]]
    if teacher is not None:
        h=np.asarray(teacher,float)
        check(h.shape==(6,) and np.isfinite(h).all(),'invalid executable proposal')
        diff=h-a
        x.extend([*diff,diff[k],diff[3+k],abs(diff[k]),abs(diff[3+k])])
    return np.array(x)

def ridge(X,y,w=None):
    X=np.asarray(X,float)
    y=np.asarray(y,float)
    check(len(X)==len(y)>0 and X.ndim==2 and np.isfinite(X).all() and np.isfinite(y).all(),'ridge input')
    if w is None:w=np.ones(len(X))
    w=np.asarray(w,float)
    check(w.shape==(len(y),) and np.isfinite(w).all() and min(w)>0,'bad weights')
    w=w/w.sum()*len(y)
    mu=np.average(X,axis=0,weights=w)
    sd=np.maximum(np.sqrt(np.average((X-mu)**2,axis=0,weights=w)),.01)
    center=np.average(y,axis=0,weights=w)
    Z=(X-mu)/sd
    coef=np.linalg.solve((Z.T*w)@Z+10.*np.eye(Z.shape[1]),(Z.T*w)@(y-center))
    return dict(mu=mu.tolist(),scale=sd.tolist(),coef=coef.tolist(),bias=center.tolist())

def predict(f,z):
    return (z-np.array(f['mu']))/np.array(f['scale'])@np.array(f['coef'])+np.array(f['bias'])

def fit_endpoint(pool,i):
    rows=[r for r in pool if r['i']==i]
    check(len({r['seed'] for r in rows})==len(rows)>0,'duplicate endpoint task')
    return ridge([features(i,r['obs'],r['base']) for r in rows],[[r['d'],r['v']] for r in rows])

def fit_score(train,method,i,side):
    check(method in MODELS,'method')
    group=method.startswith('direction')
    weighted=method in ('penalty','guard','direction_guard')
    rows=[r for r in train if r['observed'] and (method=='pooled' or r['i']==i)
          and (not group or (-1 if r['before']['d']<0 else 1)==side)]
    npos=len({r['tile'] for r in rows if r['adv']>1e-10 and not r['new_violation']})
    n=len(rows)
    if not n:return dict(n=n,npos=npos,reg=None)
    w=[(4. if r['before']['group']=='edge' else 2.) if weighted and r['lost'] else 1. for r in rows]
    X=[features(r['i'],r['obs'],r['base'],r['target']) for r in rows]
    y=[-1. if r['new_violation'] else np.clip(r['adv'],-1.,1.) for r in rows]
    return dict(n=n,npos=npos,reg=ridge(X,y,w))

def decide(method,f,endpoint,i,obs,student,teacher,eligible):
    # No future, target tile, trial result, or reference terminal status is accepted here.
    if not eligible:return dict(take=False,value=None,why='no_action')
    if not f['reg']:return dict(take=False,value=None,why='no_fit')
    v=float(predict(f['reg'],features(i,obs,student,teacher)))
    check(np.isfinite([v,*endpoint]).all(),'invalid score')
    why='take'
    if v<=0:why='value'
    elif method in ('guard','direction_guard'):
        if f['n']<6 or f['npos']<2:why='support'
        elif abs(endpoint[0])<=5 and abs(endpoint[1])<=25:why='predicted_hit'
    return dict(take=why=='take',value=v,why=why)

def fit_fold(labels,pool,held):
    tr=[r for r in labels if r['tile']!=held]
    past=[r for r in pool if r['tile']!=held]
    unseen={r['seed'] for r in labels if r['tile']==held}
    check(unseen and not unseen.intersection({r['seed'] for r in tr+past}),'scenario leakage')
    folds={}
    for i in CLOCKS:
        scores={}
        for m in MODELS:
            for side in ([-1,1] if m.startswith('direction') else [0]):
                scores[m+str(side)]=fit_score(tr,m,i,side)
        folds[str(i)]=dict(endpoint=fit_endpoint(past,i),scores=scores)
    return dict(exclude=held,training=sorted({r['seed'] for r in tr}),
                endpoint_training=sorted({r['seed'] for r in past}),clocks=folds)

def infer(fold,i,obs,student,teacher,eligible):
    clock=fold['clocks'][str(i)]
    endpoint=predict(clock['endpoint'],features(i,obs,student))
    out=dict(pred_D=float(endpoint[0]),pred_V=float(endpoint[1]))
    for m in MODELS:
        side=(-1 if endpoint[0]<0 else 1) if m.startswith('direction') else 0
        f=clock['scores'][m+str(side)]
        out[m]=dict(n=f['n'],npos=f['npos'],**decide(m,f,endpoint,i,obs,student,teacher,eligible))
    return out
