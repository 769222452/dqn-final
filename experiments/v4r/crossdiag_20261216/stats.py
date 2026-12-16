"""Descriptive paired statistics. Target and environment are crossed, not nested."""
from collections import Counter
import numpy as np

from experiments.v4r.teacher_pairs32_20261216.protocol import check
from .design import SPEC


def mean(x):
    return float(np.mean(x)) if len(x) else None


def counts(x):
    return dict(sorted(Counter(x).items()))


def summary(rows):
    complete = [r for r in rows if r["failure_category"].startswith("COMPLETED_")]
    hits = sum(r["hit"] for r in rows)
    return dict(n=len(rows),hits=hits,rate=hits/len(rows) if rows else None,
                G=mean([r["G"] for r in rows]),outcomes=counts(r["failure_category"] for r in rows),
                n_completed=len(complete), mean_abs_range_completed=mean([abs(r["dD_km"]) for r in complete]),
                mean_abs_speed_completed=mean([abs(r["dV_mps"]) for r in complete]),
                min_margin=min((r["min_margin"] for r in rows),default=None),
                avg_switches=mean([r["n_switches"] for r in rows]),
                worker_s=sum(r["wall_s"] for r in rows))


def decompose(matrix):
    """Balanced two-way sum of squares. No replicates to separate interaction and noise."""
    y = np.array(matrix,float)
    check(y.ndim==2 and min(y.shape)>=2 and np.isfinite(y).all(),"unbalanced or nonfinite table")
    g = y.mean()
    target = y.mean(axis=1,keepdims=True)-g
    env = y.mean(axis=0,keepdims=True)-g
    residual = y-g-target-env
    v = np.array([(target**2).mean(),(env**2).mean(),(residual**2).mean()])
    check(np.isclose(v.sum(),y.var(),atol=1.e-12), "variance partition")
    return dict(variance=float(y.var()),shares=(v/v.sum()).tolist() if y.var()>1.e-15 else None,
                target=y.mean(axis=1).tolist(),environment=y.mean(axis=0).tolist(),
                residual=residual.tolist(), mixed_targets=int(np.sum(np.ptp(y,axis=1)>0)),
                mixed_environments=int(np.sum(np.ptp(y,axis=0)>0)))


def paired_interval(matrix, *, grid=False):
    rng = np.random.default_rng(SPEC["bootstrap_seed"])
    B = SPEC["draws"]
    y = np.asarray(matrix,dtype=float)
    check(np.isfinite(y).all() and len(y)>0,"invalid sample")
    if grid:
        check(y.shape in ((8,8),(4,8)),"expected 8 environments and 4 targets per stratum")
        # Four draws per target stratum. The same column draws apply to all targets and arms.
        # Draw common environments first, so one-stratum summaries use the same columns.
        v = rng.integers(0,8,size=(B,8))
        u = np.hstack([rng.integers(a,a+4,size=(B,4)) for a in range(0,len(y),4)])
        z = y[u[:,:,None],v[:,None,:]].mean((1,2))
    else:
        check(y.ndim==1,"one paired difference per panel scenario")
        z = y[rng.integers(0,len(y),size=(B,len(y)))].mean(axis=1)
    return np.quantile(z,[.025,.975]).tolist()


def holdouts(y):
    """A descriptive split of an already frozen pilot. No fitting to the reserved blocks."""
    check(y.shape==(8,8),"wrong matrix")
    rows = {}
    for i in range(8):
        for j in range(8):
            tag = ("both" if j>=6 else "target") if i%4==3 else ("environment" if j>=6 else "core")
            rows.setdefault(tag,[]).append(float(y[i,j]))
    return {k:dict(n=len(v),mean=mean(v)) for k,v in rows.items()}


def comparison(pairs,left,right,grid=False):
    ok=[(p[left],p[right]) for p in pairs if p.get("comparable",True)]
    dg=np.asarray([b["G"]-a["G"] for a,b in ok],float)
    dh=np.asarray([int(b["hit"])-int(a["hit"]) for a,b in ok])
    def interval(y):
        return paired_interval(y.reshape(-1,8) if grid else y,grid=grid) if len(y)>1 else None
    return dict(expected=len(pairs),n=len(ok), rescue=int(sum(dh==1)),loss=int(sum(dh==-1)),
                gain=mean(dg), rate_change=mean(dh), hits_net=int(sum(dh)),
                positive=int(sum(dg>0)),negative=int(sum(dg<0)),zero=int(sum(dg==0)),
                both_failed_equal=sum(a["G"]==b["G"]==-4 for a,b in ok),
                gain_ci=interval(dg), rate_ci=interval(dh))


def grid_stats(pairs):
    pairs=sorted(pairs,key=lambda x:(x["target"],x["environment"]))
    check(len(pairs)==64 and [(p["target"],p["environment"]) for p in pairs]==
          [(t,e) for t in sorted({p["target"] for p in pairs})
                 for e in sorted({p["environment"] for p in pairs})],"not a complete grid")
    data=dict(targets=sorted({p["target"] for p in pairs}),
              environments=sorted({p["environment"] for p in pairs}))
    check(len(data["targets"])==len(data["environments"])==8,"bad axes")
    for group in ("all","F","M"):
        block=[p for p in pairs if group=="all" or p["stratum"]==group]
        sub={arm:summary([p[arm] for p in block]) for arm in ("SS","TT")}
        sub["TT_minus_SS"]=comparison(block,"SS","TT",True)
        both=[p for p in block if all(p[a]["failure_category"].startswith("COMPLETED_") for a in ("SS","TT"))]
        sub["completed_together"]={a:summary([p[a] for p in both]) for a in ("SS","TT")}
        sub["students_only"]=counts(p["TT"]["failure_category"] for p in block
                                    if p["SS"]["hit"] and not p["TT"]["hit"])
        sub["teachers_only"]=counts(p["SS"]["failure_category"] for p in block
                                   if p["TT"]["hit"] and not p["SS"]["hit"])
        sub["missed_by_both"]=sum(not p["SS"]["hit"] and not p["TT"]["hit"] for p in block)
        sub["common_gain_total"]=sum(p["SS"]["G"]-p["TT"]["G"] for p in both)
        data[group]=sub
    for field in ("G","hit"):
        y={arm:np.array([r[arm][field] for r in pairs],float).reshape(8,8) for arm in ("SS","TT")}
        y["TT_minus_SS"]=y["TT"]-y["SS"]
        data[field]={k:dict(values=v.tolist(),parts=decompose(v),holdouts=holdouts(v)) for k,v in y.items()}
    return data


def interaction(p):
    return (p["TT"]["G"]-p["ST"]["G"])-(p["TS"]["G"]-p["SS"]["G"])


def panel_stats(pairs):
    check(len(pairs)==len({r["scenario"] for r in pairs})==32,"panel pairing")
    out={}
    for k,block in [("all",pairs),("hard14",[p for p in pairs if p["hard"]]),
                    ("others",[p for p in pairs if not p["hard"]])]+[
                    (g,[p for p in pairs if p["stratum"]==g]) for g in "FM"]:
        sub={arm:summary([p[arm] for p in block]) for arm in ("SS","TS","ST","TT","historical_TT")}
        for x,y in [("TS","SS"),("TT","ST"),("ST","SS"),("TT","TS"),("TT","SS")]:
            sub[x+"_minus_"+y]=comparison(block,y,x)
        z=[interaction(p) for p in block if p["comparable"]]
        sub["interaction"]=dict(n=len(z),mean=mean(z),ci=paired_interval(z) if len(z)>1 else None,
                                nonzero=sum(abs(v)>1.e-10 for v in z),
                                reversal=sum((p["TT"]["G"]-p["ST"]["G"])*(p["TS"]["G"]-p["SS"]["G"])<0
                                             for p in block if p["comparable"]))
        sub["historical_tt_drift"]=sum(bool(p["historical_difference"]) for p in block)
        sub["handoff_reached"]=sum(p["handoff_reached"] for p in block)
        out[k]=sub
    return out


def label_summary(xs):
    measured = [x for x in xs if x["evaluated"]]
    untested = [x for x in xs if not x["evaluated"]]
    check(all(x["delta_G"] is None and x["different_execution"] is None for x in untested),
          "imputation of missing evidence")
    check(all(x["different_execution"] is not None and np.isfinite(x["delta_G"]) for x in measured),
          "incomplete measured label")
    return dict(n=len(xs),cases=len({x["case"] for x in xs}), status=counts(x["status"] for x in xs),
                eligible=sum(x["eligible"] for x in xs),eligible_untested=sum(x["eligible"] for x in untested),
                untested=len(untested),measured=len(measured), error_mean=mean([x["norm_rmse"] for x in xs]),
                measured_error=mean([x["norm_rmse"] for x in measured]),
                different_execution=sum(x["different_execution"] for x in measured),
                timing=counts(x["timing"] for x in measured),gain=mean([x["delta_G"] for x in measured]),
                gain_sign=counts(x["sign"] for x in measured), clipped=sum(x["clipped"] for x in xs),
                equal_reward_different_execution=sum(x["delta_G"]==0 and x["different_execution"] for x in measured),
                equal_reward_distinct_failures=sum(x["delta_G"]==0 and x["baseline_outcome"]!=x["alternative_outcome"]
                                                   for x in measured),
                rescued=sum(x["rescued"] for x in measured),lost=sum(x["lost"] for x in measured))
