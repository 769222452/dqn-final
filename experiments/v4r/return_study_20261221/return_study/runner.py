"""Dynamic, restartable full-chain scheduling. One receipt per real flight."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import multiprocessing as mp
import time
import traceback

from . import trajectory
from .identity import open_study, policies, seal
from .records import digest, encode, load, require, store

SPLITS = ("fit", "holdout")
ROLES = ("v1", "v12", "mean", "ridge", "ensemble")


def effects(parent, result, t):
    j = t // 3

    def history(d):
        return [(e["committed"], e["certified_cl"], e["source"], e["target"],
                 p["executed_CL_mean"]) for e,p in
                zip(d["execution"][j:],d["transactions"][j:],strict=True)]

    a,b = history(parent),history(result)
    k = next((i for i in range(min(len(a),len(b))) if a[i]!=b[i]), None)
    if k is None and len(a)!=len(b):
        k = min(len(a),len(b))
    return dict(first_difference_s=None if k is None else 3*k,
                first_commit_changed=a[0]!=b[0], first_interval_changed=a[:4]!=b[:4],
                target_changed=parent["execution"][j]["cl_target"]!=result["execution"][j]["cl_target"],
                certified_cl=b[0][1], executed_cl=b[0][4],
                baseline_cl=a[0][1], baseline_executed_cl=a[0][4],
                delta_return=result["row"]["G"]-parent["row"]["G"])


def init(folder, identity, bundle, verify_only):
    global _dir, _id, _spec, _actors, _selector, _model, _verify
    _dir, _id, _verify = folder, identity, verify_only
    _spec = open_study(folder, identity)
    _actors = policies(folder)
    _selector = _model = None
    if bundle is not None:
        from .learn import frozen
        _selector, _model = frozen(bundle, identity), digest(bundle)


def task(job):
    case,role,t,slot,parent_sha = job
    split, cid = case["split"], case["case_id"]
    folder = _dir/"rollouts"/split/cid
    tag = f"t{t:04}_a{slot}" if role=="fork" else role
    path = folder/(tag+".json.gz")
    actor = _actors["v1" if role=="v1" else "v12"]
    learned = role in ROLES[2:]
    require(role in (*ROLES,"parent","fork") and (not learned or _model),
            "missing model")
    key = dict(role=role, case_sha256=digest(case), actor=actor["sha256"], t=t, slot=slot,
               parent_sha256=parent_sha, model=_model if learned else None)
    kw = dict(method=role if role in ROLES else "base",collect=role=="parent",
              selector=_selector if learned else None)
    if role=="fork":
        anchor=dict(key,role="parent",t=None,slot=None,parent_sha256=None)
        parent,sig=load(folder/"parent.json.gz",_id,anchor)
        require(sig==parent_sha, "changed parent")
        kw.update(parent=parent,t=t,slot=slot)
    cached=path.exists()
    args = (case,actor,_spec["times"])
    if cached:
        result,receipt=load(path,_id,key)
    else:
        require(not _verify, f"missing flight {cid}/{tag}")
        result=trajectory.simulate(*args,**kw)
        receipt=store(path,_id,key,result)
    trajectory.validate(result,*args,**kw)
    r=result["row"]
    out=dict(split=split,case_id=cid,scenario_id=case["scenario_id"],record_sha256=receipt,
             role=role, reached=[w["t"] for w in result["windows"]])
    if role=="fork":
        obs=next(w["obs"] for w in result["windows"] if w["t"]==t)
        diag=obs["diagnostics"][slot]
        out.update(projected=diag["desired"],first_preference=diag["first_cl"],
                   guarded=diag["protected"],transition_locked=diag["locked"],identity=_id,t=t,action=slot,level_index=obs["levels"][slot],
                   features=obs["features"][slot],request=obs["actions"][slot],
                   parent_sha256=sig,effects=effects(parent,result,t),
                   **{k:r[k] for k in ("G","hit","failure_category","min_margin","t_end",
                                        "dD_km","dV_mps","n_switches")})
    else:
        first={k:next((m["t"] for m in result["margins"] if m[k]<0),None)
               for k in ("range_upper_slack_km","range_lower_slack_km","speed_upper_slack_mps")}
        out.update(row=r,first_negative=first,choices=[[w["t"],w["selected"]] for w in result["windows"]])
    return out,cached


def check_inventory(spec, parents, rows):
    wanted = {(s,c["case_id"]):c for s in SPLITS for c in spec["cases"][s]}
    actual = {(p["split"],p["case_id"]):p for p in parents}
    require(len(actual)==len(parents) and set(actual)==set(wanted), "missing parents")
    actions, missing = {}, []
    for key,p in actual.items():
        attempts=p["row"]["evidence_stats"]["attempted_steps"]
        expected = [t for t in spec["times"] if attempts>t//3]
        require(p["reached"]==expected and p["scenario_id"]==wanted[key]["scenario_id"],
                "bad checkpoint inventory")
        for t in spec["times"]:
            if t not in expected:
                missing.append(dict(split=key[0],case_id=key[1],t=t,
                                    reason=p["row"]["failure_category"]))
                continue
            for i in range(5):
                actions[key+(t,i)] = p
    require(len(rows)==len(actions),"missing action or entire checkpoint")
    for r in rows:
        key=(r["split"],r["case_id"],r["t"],r["action"])
        p=actions.pop(key,None)
        require(p is not None and r["parent_sha256"]==p["record_sha256"]
                and r["scenario_id"]==p["scenario_id"], "ambiguous parent")
    require(not actions, "unmeasured actions")
    return missing


def run(folder, identity, workers, *, bundle=None, split=None, verify_only=False):
    require(type(workers) is int and 1 <= workers <= 48, "bad worker count")
    spec=open_study(folder,identity,live=True)
    require((bundle is None and split is None) or
            (bundle is not None and split in ("dev","gate")), "invalid evaluation role")
    queue=deque((c,role,None,None,None) for s in (SPLITS if not split else [split])
                for c in spec["cases"][s] for role in (ROLES if split else ["parent"]))
    results,active=[],{}
    with (folder/"progress.jsonl").open("ab",buffering=0) as log, ProcessPoolExecutor(
            workers, mp_context=mp.get_context("spawn"), initializer=init,
            initargs=(folder,identity,bundle,verify_only)) as pool:
        while active or queue:
            while queue and len(active)<2*workers:
                job=queue.popleft()
                active[pool.submit(task,job)]=job
            for f in wait(active,return_when=FIRST_COMPLETED).done:
                c,role,t,i,_=active.pop(f)
                event=dict(timestamp=time.time(),case_id=c["case_id"],role=role,t=t,slot=i)
                try:
                    r,cached=f.result()
                except BaseException:
                    for pending in active:
                        pending.cancel()
                    log.write(encode(dict(event,error=traceback.format_exc()))+b"\n")
                    raise
                results.append(r)
                log.write(encode(dict(event,cached=cached,receipt=r["record_sha256"]))+b"\n")
                if role=="parent":
                    queue.extend((c,"fork",now,k,r["record_sha256"]) for now in r["reached"]
                                 for k in range(5))
                if len(results)%10==0 or not (queue or active):
                    print(split or "labels",len(results),"verified; outstanding",len(queue)+len(active),
                          flush=True)
    open_study(folder,identity,live=True)
    results.sort(key=lambda r:(r["case_id"],r["role"],r.get("t",-1),r.get("action",-1)))
    if split:
        return results
    parents=[r for r in results if r["role"]=="parent"]
    rows=[r for r in results if r["role"]=="fork"]
    absent=check_inventory(spec,parents,rows)
    data=dict(parents=parents,rows=rows,unreached=absent)
    path=folder/"labels.json.gz"
    if verify_only:
        require(path.exists(), "missing label archive")
    sig=store(path,identity,"labels",data)
    return data,sig


def arguments():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--policies",type=Path,required=True)
    parser.add_argument("--profile",choices=["probe","cross","smoke","full"],required=True)
    parser.add_argument("--workers",type=int,default=2)
    return parser


if __name__=="__main__":
    a=arguments().parse_args()
    spec,sig=seal(a.out,a.profile,a.policies)
    print(sig,flush=True)
    run(a.out,sig,a.workers)
