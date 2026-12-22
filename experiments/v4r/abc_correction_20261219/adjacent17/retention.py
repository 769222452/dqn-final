"""Offline head-training ablation: same executable labels, no new flight or dev information.
Do not re-label the experiment's deployed v15. This is a separate candidate."""
from .audit import score,bin_w
from .common import *

SPEC=dict(seed=18,steps=1800,batch=256,lr=.0002,L2=1e-5,trust=1.,
          source=14,scale=15,scenario_holdout=True)
def samples():
    cols=[]
    for version in range(1,16):
        for k,d in archive(version):
            for i,z in enumerate(d["labels"]):
                if i and z[3] in pc.TRAINABLE_LABEL_STATUSES:
                    cols.append((version,k,z[0],z[2]))
    obs=np.array([z[2] for z in cols])
    y=np.array([z[3] for z in cols])
    tr=np.isin([z[1] for z in cols],keys("fit"))
    check(sum(tr)==43198 and sum(~tr)==14400,"unexpected sample coverage")
    r=read(OUT/"label_audit.json")
    check(tr.sum()==r["n"],"data drift")
    return obs,y,tr,np.array([z[0] for z in cols])

def rebase(params,old,new):
    # Exact change-of-coordinates of the first affine layer, prior to training.
    ma,sa=pc.feature_scale(old,initial=False)
    mb,sb=pc.feature_scale(new,initial=False)
    w=[np.array(a,float) for a in params]
    w[1]+=((mb-ma)/sa)@w[0]
    w[0]*=(sb/sa)[:,None]
    return w

def run():
    a=model(14); b=model(15); d=np.array(b['delta'])
    obs,tg,fit,wave=samples()
    u=obs[:,-6:]
    y=(tg-u+d)/(2*d)
    prev,actual=score(a,obs)
    mu,sd=pc.feature_scale(b,initial=False)
    z=(obs-mu)/sd
    initial=rebase(a['correction_head'],a,b)
    check(np.max(abs(pc.squash(pc.forward(initial,z)[0],-d,d)-prev))<1e-10,"rebase drift")
    idx=(np.arange(len(obs)),3+obs[:,19:22].argmax(axis=1))
    oldbin=bin_w(actual[idx])
    teacher=bin_w(tg[idx])
    stable=(oldbin==teacher)
    hold=~fit
    rm=[]
    def evaluate(name,out):
        pb=bin_w(np.clip(u+out,b['bounds'][0],b['bounds'][1])[idx])
        for split,sel in [('hold_all',hold),('hold_r14',hold&(wave==15)),('fit',fit)]:
            rm.append(dict(name=name,split=split,n=int(sel.sum()),
                      normalized_mse=float(np.mean(((out[sel]+d)/(2*d)-y[sel])**2)),
                      active_w_disagreement=int(sum(sel & (pb!=teacher))),
                      flips=int(sum(sel&(oldbin!=pb))),
                      correct_to_wrong=int(sum(sel & stable & (pb!=teacher))),
                      wrong_to_correct=int(sum(sel & ~stable & (pb==teacher)))))
    evaluate('v14',prev)
    evaluate('v15',score(b,obs)[0])
    for trust in (0.,SPEC['trust']):
        # Same batches, same initialization. Additional W retention only on previously
        # matching active bins, not on rows that need changing to match the executable teacher.
        w=[a.copy() for a in initial]
        first=[np.zeros_like(t) for t in w];second=[x.copy() for x in first]
        rng=np.random.default_rng(SPEC['seed'])
        table_ids=np.flatnonzero(fit)
        target0=(prev+d)/(2*d)
        for i in range(1,SPEC['steps']+1):
            j=table_ids[rng.integers(0,len(table_ids),SPEC['batch'])]
            raw,h=pc.forward(w,z[j])
            p=pc.squash(raw,0.,1.)
            err=p-y[j]
            hidx=(np.arange(len(j)),idx[1][j])
            err[hidx]+=trust*stable[j]*(p-target0[j])[hidx]
            grads=pc.backward(w,h,2*err*p*(1-p)/p.size)
            for r,t in enumerate(w):
                g=grads[r]+SPEC['L2']*t
                first[r]=.9*first[r]+.1*g
                second[r]=.999*second[r]+.001*g*g
                t-=SPEC['lr']*(first[r]/(1-.9**i))/(np.sqrt(second[r]/(1-.999**i))+1e-8)
        out=pc.squash(pc.forward(w,z)[0],-d,d)
        typ="warm_trust" if trust else "warm"
        evaluate(typ,out)
        data=dict(parent=a['sha256'],initial_and_scaling=b['sha256'],code=file_sha256(Path(__file__)),
                  spec=dict(SPEC,trust=trust),experiment=META['id'],
                  weights=[v.tolist()for v in w],scale=dict(mean=mu.tolist(),std=sd.tolist()),
                  train=digest(keys("fit")),panel=digest(keys("hold")),active=typ)
        save(OUT/f"{typ}_offline.json",dict(data=data,sha256=digest(data)))
    table("retention.csv",rm)
    print([r for r in rm if r["split"]=="hold_all"])

if __name__=="__main__":
    run()
