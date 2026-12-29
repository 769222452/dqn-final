"""Offline selective residual distillation. Online inputs: initial and current measured observations, frozen proposal, legal box."""
import math
import numpy as np
from study import digest,guard

def kernel(a,b,scale):
    d=np.maximum(0.,(a*a).sum(1)[:,None]+(b*b).sum(1)-2*a@b.T)
    return np.exp(-.5*d/scale**2)

def applies(design,o):
    guard(len(o)==30 and np.isfinite(o).all() and o[3]==0,'opening input')
    d,v=[round(x*1000,8) for x in o[11:13]]
    tile='x%dy%d'%(math.floor((d-2187.5)/12.5),math.floor((v-1325)/25))
    return d>=2275 and v<1400 and round(2400+800*o[1]-design['nominal'],1)<0 and tile in design['opening']['tiles']

def residual(m,o):
    z=(np.asarray(o)[m['cols']]-m['mu'])/m['sd']
    return kernel(z[None,:],np.asarray(m['Z']),m['scale'])[0]@np.asarray(m['alpha'])

def act(design,heads,role,first,i,obs,base,box):
    guard(role in ('I','S','D','W','C','J') and len(obs)==30 and len(base)==6 and
          np.isfinite(obs).all() and np.isfinite(base).all() and abs(obs[3]-i*48/1200)<1.e-10,'online input')
    if role=='S' or not applies(design,first):return list(base)
    if i==0:
        guard(obs==first,'different opening')
        a=np.clip(np.asarray(base)+residual(design['opening'],first),*box)
        k='plain' if role=='D' else 'weighted' if role in ('W','J') else None
    else:
        a=np.asarray(base)
        k='corr'+str(i) if role in ('C','J') and i in (1,12) else None
    if k is None:return a.tolist()
    return np.clip(a+residual(heads[k],obs),*box).tolist()

def weights(r,plain):
    if not r['observed']:return 0.,1.
    g=r['adv']
    guard(math.isfinite(g) and r['status']=='MEASURED','unmeasured advantage')
    if plain:return 1.,1.
    # A successful incumbent is an anchor. Gains have to survive end-to-end execution.
    if r['new_violation'] or r['lost'] or g<=1.e-10:
        return 0.,1.+min(4.,abs(g))+(2. if r['lost'] else 0.)
    return min(4.,g),1.

def fit_one(design,labels,i,plain=False):
    rows=[r for r in labels if r['clock']==i and r['obs'] is not None]
    guard(rows and all(r['obs'][3]==i*48/1200 for r in rows),'training clock')
    if i==0:
        p=design['opening'];cols=p['cols'];m=p['mu'];s=p['sd'];b=p['scale'];lam=max(.3,p['lam'])
    else:
        cols=[0,1,2,4,5,6,7,8,9,11,12,13,14,15,16,22,23,24,25,26,27,28,29]
        x=np.array([r['obs']for r in rows])[:,cols]
        m=x.mean(0).tolist();s=np.maximum(x.std(0),.025).tolist();b=3.;lam=1.
    z=(np.array([r['obs']for r in rows])[:,cols]-m)/s
    w,a=np.array([weights(r,plain)for r in rows]).T
    # Sum w * ||res - (teacher - incumbent)||^2 + a * ||res||^2 + lambda * RKHS norm^2.
    diff=np.array([np.subtract(r['target'],r['base']) if r['observed'] else np.zeros(6) for r in rows])
    alpha=np.linalg.solve(kernel(z,z,b)+np.diag(lam/(a+w)),diff*(w/(a+w))[:,None])
    guard(np.isfinite(alpha).all(),'model invalid')
    return dict(cols=cols,mu=m,sd=s,scale=b,lam=lam,Z=z.tolist(),alpha=alpha.tolist(),
                w=w.tolist(),anchor=a.tolist(),n=len(rows),n_teacher=int(sum(w>0)),clock=i)

def fit(design,labels):
    expected={(x['seed'],i)for x in design['train']for i in (0,1,12)}
    guard(len(labels)==len(expected)==144 and {(r['seed'],r['clock'])for r in labels}==expected,'fit population')
    guard(not {x['seed']for x in design['eval']}&{s for s,i in expected},'leak')
    for r in labels:
        guard(r['observed']==(r['adv']is not None)==(r['status']=='MEASURED'),'outcome missingness')
        if r['observed']:
            guard(r['adv']==r['G1']-r['G0'] and r['base']!=r['target'] and
                  np.isfinite(r['target']).all()and len(r['target'])==6,'reward or action mismatch')
    return dict(plain=fit_one(design,labels,0,True),weighted=fit_one(design,labels,0),
                corr1=fit_one(design,labels,1),corr12=fit_one(design,labels,12))
