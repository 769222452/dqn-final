"""Measured 48 s response of requests. Additional targets are drawn from simulator receipts only."""
from bench import *
from response34 import variables,level,LEVELS,response_inputs,train
from collections import defaultdict

def vec(o,r,w):
    z=response_inputs(o,r,w)
    # Transition terms use only the last observed request and the present state.
    q=.9+.1*o[7]
    goal=min(r,.95*(1.+o[6]*.1))
    e=(goal-q)/.20
    v=(2400.+800.*o[1]-1600.)/300.
    c=(o[16]-.60)*3.
    g=o[2]*12.
    transition=w-o[15]
    dq=(q-.65)*4.
    extra=np.asarray([np.tanh(1.5*e),np.tanh(6*e),abs(e),v*e,v*g,e*c,v*dq,v*dq*w,
        e*e*w,e*g*w,dq*g*w,e*w*w,v*w*w,dq*w*w,w*c*c,v*v*w,w*g*g,transition*abs(transition),
        transition*dq,transition*v,transition*g,abs(transition),w*o[6],w*o[23]*5.,c**3,dq**3,
        o[8]*w,o[9]*dq,o[9]*w*dq,e*o[6],v*o[6],g*o[6],e*o[9]])
    return np.clip(np.r_[z,extra],-9.,9.)

def samples(u):
    d=u['data']
    for i in range(17,len(d['plans'])):
        if len(d['steps'])<16*i+16:continue
        final=d['steps'][16*i+15]
        if final[1]!=48*(i+1):continue
        teacher=not u['decisions']
        o=d['labels'][i][0] if teacher else u['decisions'][i]['obs']
        h0,v0=40000.+o[0]*1.e4,2400.+800.*o[1]
        h1,v1=final[2:4]
        r=d['plans'][i][1][2]
        w=d['requests'][4*i]['requested_w']
        check(all(q['requested_w']==w for q in d['requests'][4*i:4*i+4]),'not one tier')
        dv=(v0-v1)/48.
        e=dv+9.8*(h0-h1)/(24.*(v0+v1))
        # Keep distinct simulator states distinct. Below is just a regression de-dup key,
        # never a prefix or evidence-reuse key.
        token=None if teacher else (i,u['decisions'][i]['state_sha256'],r,w)
        yield token,vec(o,r,w),np.array([dv,e]),level(w),i

def examples(pools,reference=False):
    rows=[]
    by_seed=defaultdict(dict)
    for k in pools:
        check(k in ('historical','pilot','probe35','rescue_fit','fresh_fit'),'forbidden fit pool')
        uid,results=verified(k,True)
        plans=read(D/'runs'/k/'plan.json')
        for x in plans['tasks']:
            s=x['seed']
            key=s+('_B' if k in ('pilot','probe35') else '_T' if reference else '_I')
            u=unpack(uid,key,results[key]['sha'])
            if 'trials'in u:
                check(not reference,'no T for interventions')
                trials=[u,*[r for r in u['trials'].values() if r is not None]]
            else:trials=[u]
            seen=by_seed[s]
            for trial in trials:
                for token,z,y,l,i in samples(trial):
                    sig=token if token else ('teacher',i)
                    if sig in seen:
                        check(np.array_equal(seen[sig],y),'unexpected equal input divergence')
                        continue
                    seen[sig]=y
                    rows.append((z,y,x['tile'],l,s,i))
    return rows

def errors(rows,pred):
    actual=np.stack([x[1]for x in rows])
    check(actual.shape==pred.shape and np.isfinite(pred).all(),'expected complete predictions')
    err=pred-actual
    output=[]
    for j in [-1]+list(range(6)):
        mask=np.asarray([j==-1 or r[3]==j for r in rows])
        if not mask.any():continue
        x=err[mask]
        output.append(dict(level='all' if j<0 else LEVELS[j],n=len(x),
           bias=float(x[:,0].mean()),mae=float(abs(x[:,0]).mean()),p95=float(np.quantile(abs(x[:,0]),.95)),
           energy_mae=float(abs(x[:,1]).mean())))
    return output

def fit(pools=('pilot','probe35'),reg=2.5):
    check(('pilot'in pools) != ('historical'in pools),'use historical or pilot parent once')
    rows=examples(pools)
    X=np.stack([r[0]for r in rows])
    Y=np.stack([r[1]for r in rows])
    folds=np.asarray([int(sha(x[2].encode())[:12],16)%5 for x in rows])
    pred=np.zeros_like(Y)
    for i in range(5):
        test=folds==i
        pred[test]=X[test]@train(X[~test],Y[~test],reg)
    return dict(sources={k:verified(k)[0] for k in pools},version=sha(Path(__file__).read_bytes()),
        beta=train(X,Y,reg).tolist(),reg=reg,cross=errors(rows,pred))

def compare():
    model=fit()
    b=read(D/'runs/pilot/plan.json')['aux']
    # Independent trajectories within a reused diagnostic cohort, not new scenarios.
    r=examples(('historical',),reference=True)
    out=[]
    x=np.stack([q[0] for q in r])
    old=np.asarray(b['beta'])
    # Recover the original design matrix directly, avoiding any clipping differences.
    a=[];uid,items=verified('historical')
    for case in read(D/'runs/historical/plan.json')['tasks']:
        key=case['seed']+'_T';u=unpack(uid,key,items[key]['sha']);d=u['data']
        for i in range(17,len(d['plans'])):
            if 16*i+16>len(d['steps']) or d['steps'][16*i+15][1]!=48*(i+1):continue
            a.append(response_inputs(d['labels'][i][0],d['plans'][i][1][2],d['requests'][4*i]['requested_w']))
    raw=np.array(a)@old
    for name,stats in [('historical_I_only',errors(r,np.c_[raw,raw])),('plus_controlled_actions',errors(r,x@np.array(model['beta'])))]:
        for line in stats:
            if name=='historical_I_only':line['energy_mae']=None
            out.append(dict(model=name,**line))
    save(D/'fit35/response.json',model)
    table(D/'fit35/auxiliary.csv',out)
    table(D/'fit35/by_tile_cv.csv',model['cross'])
    print('measured closure',model['cross'][0])
    for x in out:
        if x['level'] in ('all',1.):print(x)
if __name__=='__main__':compare()
