"""Estimate the outcome of an unbraked high-pressure continuation from actual complete rollouts.

This model ranks candidate actions. It never supplies a label or replaces a rollout.
"""
from bench import *
import improve36 as ext
from response34 import variables

def vec(o):
    # Keep the demand and task identifier out of this model. The two labels are
    # the effective total speed decrease and its first temporal moment.
    v=(2400.+800.*o[1]-1650.)/200.
    h=(40000.+1.e4*o[0]-23000.)/2600.
    tau=(1200.-1200.*o[3])/624.
    q=.9+.1*o[7]
    d=(min(.95,.95*(1+.1*o[6]))-q)*5.
    w=o[15]
    c=(o[16]-.70)*2.
    k=o[9];k2=o[23]*8.;L=o[8]
    p=o[6]
    tilt=o[2]*14.
    return np.clip(np.array([1.,v,h,tau,q,d,w,c,k,k2,L,p,tilt,o[17]*.25,
                     d*tau,w*tau,tilt*tau,k*tau,k2*tau,p*tau,L*tau,v*tau,v*d,
                     k*d,c*d,k2*d,tilt*d,d*d,c*v,c*tau,tau*tau]),-3.,3.)

def base(o):
    v=2400.+800.*o[1]
    # Weak shrinkage target. The regression observes the same projection at fit time.
    _,_,tau=variables(o)
    a=.458+.00016*(v-1580.-tau*.2)
    return np.array([a,a+.000012*tau])

def demands(o,coef):
    k,a,tau=variables(o)
    av,ad=base(o)+vec(o)@coef
    av=float(np.clip(av,.26,.77));ad=float(np.clip(ad,.26,.80))
    return float(k+(a-ad)*tau*tau/2000.),float((a-av)*tau),av,ad

def training():
    uid,db=verified('early_historical',True)
    plan=read(D/'runs/early_historical/plan.json')
    check(plan['group']=='historical' and plan['tasks']==ext.coverage('historical'),'no extra data')
    points=[]
    for x in plan['tasks']:
        key=x['seed']+'_B'
        u=unpack(uid,key,db[key]['sha'])
        z=u['trials']['coast']
        r=row(z)
        # Stop if provenance ever changes. Do not condition a fit on selective
        # survival in a future run. This fit uses one sealed complete cohort only.
        check(r['time']==1200. and not r['violation'] and len(z['decisions'])==25,'incomplete coast fit')
        for q in z['decisions'][13:]:
            i=q['index']
            o=q['obs']
            k,a,t=variables(o)
            y=np.array([a-r['v']/t,a+2000.*(k-r['d'])/(t*t)])
            points.append(dict(seed=x['seed'],tile=x['tile'],index=i,
                        o=o,x=vec(o),b=base(o),y=y,truth=np.array([r['d'],r['v']])))
    return uid,points

def fit(reg=12.):
    uid,z=training()
    X=np.stack([r['x']for r in z])
    Y=np.stack([r['y']-r['b']for r in z])
    def estimate(t):
        x=X[t]
        return np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@Y[t])
    grid=np.array([q['tile'] for q in z])
    stats=[]
    for tile in sorted(set(grid)):
        beta=estimate(grid!=tile)
        for q in (x for x in z if x['tile']==tile):
            for name,coef in [('prior',np.zeros_like(beta)),('learned',beta)]:
                d,v,*_=demands(q['o'],coef)
                stats.append(dict(seed=q['seed'],tile=tile,tick=q['index'],method=name,
                             err_d=d-q['truth'][0],err_v=v-q['truth'][1]))
    out=[]
    for j in (13,15,17,20,23,24):
        for name in ('prior','learned'):
            r=[q for q in stats if q['tick']==j and q['method']==name]
            out.append(dict(tick=j,method=name,n=len(r),mae_v=float(np.mean([abs(q['err_v'])for q in r])),
                     mae_d=float(np.mean([abs(q['err_d'])for q in r]))))
    b=estimate(np.ones(len(z),bool))
    check(np.isfinite(b).all(),'numeric')
    save(D/'fit37/coast.json',dict(coef=b.tolist(),reg=reg,study=uid,code=sha(Path(__file__).read_bytes()),
        prior='high pressure continuation only, not reachability',n=len(z),tasks=len(set(r['seed'] for r in z))))
    table(D/'fit37/cv.csv',stats)
    table(D/'fit37/summary.csv',out)
    for r in out:
        if r['tick']in (13,17,24):print(r)
if __name__=='__main__':fit()
