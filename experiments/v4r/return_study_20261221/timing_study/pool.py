"""One authenticated receipt per full flight or paired continuation."""
import gzip
from return_study.records import require,digest,store,load,unpack,sha
from return_study.runner import effects
from .protocol import verify,HISTORY
from .flight import simulate,validate,STARTS,ARMS


def init(folder,history,spec,ident,check):
    global out,old,design,policy,identity,verify_only
    out,old,design,identity,verify_only=folder,history,spec,ident,check
    require(digest(spec)==ident,"identity drift")
    policy=verify(history,spec)


def match(result,case):
    cid=case["case_id"]
    blob=(old/"rollouts"/"fit"/cid/"parent.json.gz").read_bytes()
    require(sha(blob)==design["reference_receipts"][cid],"old input drift")
    obj=unpack(gzip.decompress(blob))
    meta=obj["content"]
    require(meta["identity"]==HISTORY and digest(meta)==obj["sha256"]
            and meta["key"]["case_sha256"]==digest(case) and meta["key"]["actor"]==policy["sha256"],
            "invalid historical receipt")
    ref=meta["value"]
    for k in ("plans","steps","execution","margins"):
        require(digest(ref[k])==digest(result[k]),"historical parent mismatch "+cid+" "+k)
    for k in ("hit","failure_category","G","t_end","dD_km","dV_mps","n_switches"):
        require(result["row"][k]==ref["row"][k],"historical outcome drift")


def run_one(job):
    cid,t,direction,length,parent_sha=job
    case=next(x for x in design["cases"] if x["case_id"]==cid)
    folder=out/"flights"/cid
    key=dict(case=digest(case),policy=policy["sha256"])
    kw={}
    tag="parent"
    if t is not None:
        require(case["split"]=="fit" and t in STARTS and (direction,length) in ARMS,"bad fork")
        parent,sig=load(folder/"parent.json.gz",identity,key)
        require(parent_sha==sig,"parent changed")
        key.update(parent=sig,t=t,direction=direction,length=length)
        kw=dict(parent=parent,t=t,direction=direction,length=length)
        tag=f"{t:03}_{direction:+d}_{length:02}"
    path=folder/(tag+".json.gz")
    cached=path.exists()
    if not cached:
        require(not verify_only,"missing receipt "+str(path))
        data=simulate(case,policy,**kw)
        store(path,identity,key,data)
    data,sig=load(path,identity,key)
    margins=validate(data,case,policy,**kw)
    row=data["row"]
    result=dict(case_id=cid,split=case["split"],area=case["area"],scenario_id=case["scenario_id"],
                target_id=case["target_id"],demand_km=case["target"]["range_km"],
                demand_mps=case["target"]["speed_mps"],t=t,direction=direction,length=length,
                record_sha256=sig,parent_sha256=parent_sha,**margins,
                **{k:row[k] for k in ("hit","G","failure_category","min_margin","violated_constraints",
                    "dD_km","dV_mps","n_switches","t_end","wall_s","channels")})
    if t is None:
        if case["split"]=="fit":
            match(data,case)
        result["reached"]=[t0 for t0 in STARTS if str(t0) in data["snapshots"]]
        result["first_warning"] = {k:next((z["t"] for z in data["margins"] if z[k]<0),None)
              for k in ("range_lower_slack_km","range_upper_slack_km","speed_upper_slack_mps")}
    else:
        during=[x for x in data["windows"] if t<=x["t"]<t+length]
        result.update(**effects(parent,data,t),
                      baseline_hit=parent["row"]["hit"],attempted=len(during),
                      unsaturated=sum(w["selected"]!=0 for w in during))
    return result,cached
