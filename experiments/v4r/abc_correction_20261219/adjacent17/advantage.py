"""Learn the value of crossing the closest w threshold for one 12 s request."""
from .rollout import *
from collections import Counter

FEATURES=["t_frac","pred_D","pred_V","q","estimated_drag","gamma","CL_target","prior_w",
          "continuous_w","offset","delta_CL","direction","signed_D","signed_V",
          "signed_time_left","signed_step"]
FIT=dict(seeds=PROTOCOL["fit_seeds"],epochs=150,width=12,lr=.004,l2=.025,
         ridge=10.,folds=5,gate=.01,feature_names=FEATURES)

def net(z,y,seed):
    rng=np.random.default_rng(seed)
    params=pc.init(rng,[z.shape[1],FIT['width'],1])
    # Mean prediction at initialization, nonlinear mean regression on unshaped G differences.
    params[-2][:]=0.
    params[-1][:]=y.mean()
    m=[np.zeros_like(w) for w in params]
    v=[w.copy() for w in m]
    history=[]
    for epoch in range(1,FIT['epochs']+1):
        out,h=pc.forward(params,z)
        diff=out-y[:,None]
        history.append(float(np.mean(diff**2)))
        grads=pc.backward(params,h,2*diff/len(y))
        for i,w in enumerate(params):
            g=grads[i]+(FIT["l2"]*w if i%2==0 else 0.)
            m[i]=.9*m[i]+.1*g
            v[i]=.999*v[i]+.001*g*g
            w-=FIT['lr']*(m[i]/(1-.9**epoch))/(np.sqrt(v[i]/(1-.999**epoch))+1e-8)
    check(np.isfinite(history).all(),"invalid regression")
    return dict(weights=[p.tolist() for p in params],loss=history)

def fit(xs,ys):
    x=np.array(xs,float); y=np.array(ys,float)
    check(x.shape==(len(y),len(FEATURES)) and len(y)>=6 and np.isfinite(x).all() and np.isfinite(y).all(),"training panel")
    mu=x.mean(axis=0);std=np.maximum(x.std(axis=0),1e-6)
    z=(x-mu)/std
    coef=np.linalg.solve(z.T@z+FIT["ridge"]*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return dict(config=FIT,mean=mu.tolist(),std=std.tolist(),ridge=coef.tolist(),intercept=float(y.mean()),
                nets=[net(z,y,s) for s in FIT["seeds"]])

class Selector:
    def __init__(self,policy):
        check(policy["config"]==FIT and len(policy['nets'])==5,"Wrong selector")
        self.mu=np.asarray(policy["mean"])
        self.sd=np.asarray(policy["std"])
        self.p=[list(map(np.array,q["weights"])) for q in policy["nets"]]
        self.r=np.array(policy["ridge"]);self.bias=policy["intercept"]
        check(np.all(self.sd>0),"invalid scaler")
    def __call__(self,obs):
        z=(np.asarray(obs)-self.mu)/self.sd
        check(z.shape==(len(FEATURES),) and np.isfinite(z).all(),"inference input")
        preds=[float(pc.forward(p,z[None,:])[0][0,0]) for p in self.p]
        r=float(z@self.r+self.bias)
        mean=float(np.mean(preds));sd=float(np.std(preds))
        check(np.isfinite([r,mean,sd]).all(),"prediction overflow")
        return dict(mu=mean,sd=sd,score=mean-sd,ridge=r,apply=mean-sd>FIT["gate"],
                    ridge_apply=r>FIT["gate"],members=preds)

def fold_eval(x,y,ids):
    check(len(set(ids))==len(ids)==len(y),"one training pair per field")
    indices=np.random.default_rng(PROTOCOL["oof_seed"]).permutation(len(ids))
    out=[]
    for j,test_idx in enumerate(np.array_split(indices,FIT["folds"])):
        tr=np.setdiff1d(indices,test_idx)
        check(not set(ids[tr])&set(ids[test_idx]),"cross-fold leak")
        choose=Selector(fit(x[tr],y[tr]))
        for i in test_idx:
            q=choose(x[i])
            out.append(dict(k=int(ids[i]),fold=j,adv=float(y[i]),mu=q['mu'],spread=q['sd'],
                            score=q["score"],apply=q["apply"],ridge=q["ridge"],ridge_apply=q["ridge_apply"]))
    check(sorted(r['k']for r in out)==sorted(ids),"OOF coverage")
    return sorted(out,key=lambda r:r['k'])

def label_rows():
    rows=[]; hashes={}
    paths={int(p.name.split('.')[0]):p for p in (OUT/"train").glob("*.json.gz")}
    check(set(paths)==set(keys("fit")),"Incomplete training ledger")
    for k in keys("fit"):
        d=unpack(paths[k])
        validate_pair(d,k)
        hashes[str(k)]=file_sha256(paths[k])
        a=d['flight']['row']; e=d['event']
        b=d['alternative']['row'] if e else None
        r=dict(k=k,eligible=e is not None,t=e['t'] if e else None,
               w=W[e['a']%6] if e else None,neighbor=W[e['alt']%6] if e else None,
               G=a['G'],hit=a['hit'],end=a['failure_category'],dD=a['dD_km'],dV=a['dV_mps'],
               alt_G=b['G'] if b else None,alt_hit=b['hit'] if b else None,
               alt_end=b['failure_category'] if b else None,
               alt_dD=b['dD_km'] if b else None,alt_dV=b['dV_mps'] if b else None,
               advantage=d.get('advantage'),seconds=d['elapsed'],x=e['x'] if e else None)
        rows.append(r)
    return rows,hashes

def train():
    rows,hashes=label_rows()
    table("pairs.csv",rows)
    p=[r for r in rows if r['eligible']]
    x=np.asarray([r["x"] for r in p]); y=np.array([r["advantage"] for r in p])
    ids=np.array([r["k"]for r in p])
    oof=fold_eval(x,y,ids)
    table("oof.csv",oof)
    policy=fit(x,y)
    manifest=dict(protocol=run_id(),parent=model(15)["sha256"],cases=hashes,fit_ids=ids.tolist(),
                  code=file_sha256(Path(__file__)),network=policy)
    frozen=dict(data=manifest,sha256=digest(manifest))
    save(OUT/"frozen_policy.json",frozen)
    lookup={r['k']:r for r in p}
    stats=dict(total=len(rows),eligible=len(p),positive=int(sum(y>0)),negative=int(sum(y<0)),zero=int(sum(y==0)),
               possible_gains=sum(not r['hit'] and r['alt_hit'] for r in p),
               possible_losses=sum(r['hit'] and not r['alt_hit'] for r in p),model=frozen["sha256"])
    for f in ("apply","ridge_apply"):
        chosen=[r for r in oof if r[f]]
        stats[f]=dict(n=len(chosen),positive=sum(r["adv"]>0 for r in chosen),negative=sum(r["adv"]<0 for r in chosen),
                      gain=sum(not lookup[r["k"]]['hit'] and lookup[r["k"]]['alt_hit'] for r in chosen),
                      loss=sum(lookup[r["k"]]['hit'] and not lookup[r["k"]]['alt_hit'] for r in chosen),
                      mean_adv_all=sum(r["adv"]for r in chosen)/len(rows))
    save(OUT/"fit_report.json",stats)
    print(stats)

@lru_cache(None)
def frozen():
    data=read(OUT/"frozen_policy.json")
    m=data["data"]
    check(m['protocol']==run_id() and m["parent"]==model(15)["sha256"]
          and m['code']==file_sha256(Path(__file__)) and digest(m)==data["sha256"]
          and set(m['fit_ids'])<=set(keys("fit")) and set(m["cases"])==set(map(str,keys('fit'))),
          "invalid checkpoint")
    return data["sha256"],Selector(m['network'])

if __name__=="__main__":
    train()
