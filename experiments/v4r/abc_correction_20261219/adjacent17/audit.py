"""Hold the observations/teacher labels fixed across generations. Do not fit from development."""
from .common import *
from collections import Counter

def score(m, obs, scaler=None, initial=False):
    mu,sd=pc.feature_scale(scaler or m, initial=initial)
    z=pc.forward([np.asarray(x) for x in m["plan_head" if initial else "correction_head"]],
                 (obs-mu)/sd)[0]
    lo,hi=map(np.asarray,m["bounds"])
    if initial:
        return pc.squash(z,lo,hi)
    d=np.asarray(m["delta"])
    u=pc.squash(z,-d,d)
    return u,np.clip(obs[:,-6:]+u,lo,hi)

def bin_w(v):
    levels=np.arange(6)/5
    dist=abs(v[:,None]-levels)
    return (dist<=dist.min(axis=1)[:,None]+1e-12).argmax(axis=1)

def run():
    ledger=[]; kept=[]; metrics=[]; first=[]; truth=[]
    for v in range(1,16):
        for k,d in archive(v):
            split=CASES[k]["split"]
            good=0
            for i,(obs,raw,target,st,detail) in enumerate(d["labels"]):
                if st not in pc.TRAINABLE_LABEL_STATUSES:
                    continue
                if i==0:
                    if split=="hold" and v==1:
                        first.append(obs)
                    continue
                good+=1
                period=int(np.argmax(obs[19:22]))
                check(list(obs[-6:])==d["plans"][i-1][1],"plan memory")
                active=3+period
                truth.append((v,k,i,split,st,period,float(obs[-6+active]),target[active],raw[active],
                              int(np.max(abs(np.subtract(target,raw)))>1e-9)))
                if split=="hold":
                    kept.append((obs,target,period,v))
            r=d["row"]
            ledger.append(dict(source=v-1,split=split,k=k,hit=int(r["hit"]),G=r["G"],
                               failed=int(r["failed"]),physical=int(r["physical_violation"]),n=good))
    table("collection.csv",ledger)
    obs=np.array([z[0] for z in kept]);tg=np.array([z[1] for z in kept])
    j=np.array([z[2] for z in kept])
    idx=(np.arange(len(j)),3+j)
    target=tg-obs[:,-6:]
    waves=np.array([z[3] for z in kept])
    check(len(obs)==14400,"Holdout coverage changed")
    d=np.array(model(15)["delta"])
    ids=np.nonzero(waves==15)[0]
    q=bin_w(tg[idx])
    for v in range(1,16):
        m=model(v);initial=score(m,np.array(first),initial=True)
        corr,plan=score(m,obs)
        eval_loss=np.mean(((corr-target)/(2*d))**2,axis=1)
        sel=waves<=v
        check(abs(float(eval_loss[sel].mean())-np.mean(np.square(m["correction_diagnostics"]["holdout_rmse"])))<1e-8,"MSE reconstruction")
        wb=bin_w(plan[idx]); werr=wb!=q
        wdist=abs((plan[idx]-.1)% .2-.1)
        r=dict(v=v,train_n=m["label_training"]["train_correction_labels"],
               own_mse=eval_loss[sel].mean(),common_mse=eval_loss.mean(),
               last_panel_mse=eval_loss[ids].mean(),teacher_w_disagree=werr.mean(),
               near_boundary=(wdist>=.08).mean(),active_w_mae=np.mean(np.abs(plan[idx]-tg[idx])),
               active_r_mae=float(abs(plan[np.arange(len(j)),j]-tg[np.arange(len(j)),j]).mean()),
               best_step=min(m["correction_diagnostics"]["history"],key=lambda p:p[1])[0])
        if v>1:
            # This diagnostic scaler intervention is never deployed.
            _,mixed=score(model(v-1),obs,scaler=m)
            _,mixed2=score(m,obs,scaler=model(v-1))
            r.update(first_abs=float(abs(initial-oldfirst).mean()),change=float(np.mean(wb!=oldbin)),
                     scaler_only=float(np.mean(bin_w(mixed[idx])!=oldbin)),
                     weights_only=float(np.mean(bin_w(mixed2[idx])!=oldbin)),
                     w_shift=float(np.mean(abs(plan[idx]-oldplan[idx]))),
                     near_flips=int(np.sum((wb!=oldbin)& (wdist>=.08))),flips=int(np.sum(wb!=oldbin)))
        else:
            r.update({k:None for k in ("first_abs","change","scaler_only","weights_only","w_shift","near_flips","flips")})
        oldfirst,oldbin,oldplan=initial,wb,plan
        metrics.append(r)
        print(v,round(r["own_mse"],8),round(r["common_mse"],8),r["flips"],round(r["teacher_w_disagree"],4))
    table("heads.csv",metrics)
    a=[z for z in truth if z[3]=="fit"]
    z=dict(n=len(a),fields=len({u[1] for u in a}),clip=sum(u[-1] for u in a),
           active_clip=sum(abs(u[7]-u[8])>1e-9 for u in a),hold_same=sum(abs(u[7]-u[6])<1e-9 for u in a),
           status=Counter(u[4]for u in a),rounds=15)
    check(z["n"]==model(15)["label_training"]["train_correction_labels"],"fit size")
    save(OUT/"label_audit.json",z)
    print(z,metrics[-1])
if __name__=="__main__":
    run()
