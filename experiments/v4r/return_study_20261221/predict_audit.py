"""Read-only audit of three-arm cloud evidence. No trajectories run here."""
import run
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import predict_run as m
from predict_summary import summarize, _validate
from return_study.records import encode,digest,require,load,sha,put,unpack
from return_study.diagnose import csvfile


def pressure_options(ts):
    """Mutually exclusive reasons on the current branch, not on unflown V2 states."""
    b=ts[0]
    if b["a"]%6:
        return "braking",None
    options=[z for z in ts[1:] if z["a"]%6==0]
    full=[z for z in options if z["valid"]]
    if not options:
        return "no_distinct_action",None
    if b["settled"]:
        return "reference_in_band",None
    if not full:
        return "no_complete_alternative",None
    if not b["valid"]:
        return "reference_incomplete",None
    difference=b["cost"]-min(z["cost"] for z in full)
    if difference<=0:
        return ("equal" if difference==0 else "worse"),difference
    gate=m.v3.RULE["min_improvement"]
    return ("positive_small" if difference<gate else "eligible"),difference


def decisions(g,c,x):
    for req in x["requests"]:
        pr=req["prediction"]
        if pr is None:
            continue
        t=req["t"]
        ts=pr["trials"]
        b=ts[0]
        z=ts[pr["choice"]]
        i=int(t/3)
        ex=x["execution"][i]
        alts=[j for j in ts if j["a"]!=b["a"] and j["a"]%6==b["a"]%6]
        proposals=[j for j in alts if j["preferred"]!=b["preferred"]]
        bucket,value=pressure_options(ts)
        yield dict(panel=g,case_id=c["case_id"],scenario_id=c["scenario_id"],target_id=c["target_id"],
            t_s=t,actions=len(ts),complete=sum(j["valid"] for j in ts),reference=b["a"],chosen=z["a"],
            pressure_status=bucket,pressure_gain=value,
            w0=b["a"]%6==0,cl_options=len(alts),cl_distinct_preference=len(proposals),
            cl_complete=sum(j["valid"] for j in alts),changed=z["a"]!=b["a"],
            cl_only=z in alts,preferred_change=b["preferred"]!=z["preferred"],
            nominal_gain=b["cost"]-z["cost"] if b["valid"] and z["valid"] else None,
            reference_valid=b["valid"],reference_dD=b["dD"],reference_dV=b["dV"],
            picked_dD=z["dD"],picked_dV=z["dV"],min_mach_margin=z["margin"],valid=z["valid"],
            fallback=pr["short"] is not None,settled=b["settled"],forecast_s=pr["wall_s"],
            requested_w=req["requested_w"],cl_reference=b["preferred"],cl_preferred=z["preferred"],
            first_cl=ex["certified_cl"],first_channel=ex["channel"],first_committed=ex["committed"])


def first_pair(g,c,b,x):
    # A changed tag or a nominal request alone does not demonstrate a different physical trajectory.
    def first(left,right,keys):
        for one,two in zip(left,right):
            if any(one[k]!=two[k] for k in keys):
                return one["t"]
        return None
    def signature(ex):
        return [(e["t"],e["committed"],e["certified_index"],e["source"],e["target"])
                for e in ex["execution"]]
    act=first(b["requests"],x["requests"],["action"])
    step=first(b["execution"],x["execution"],["committed","certified_index","source","target"])
    times=[u["t"] for u in x["requests"] if u["action"]!=u["v2_action"]]
    bs,xs=b["row"],x["row"]
    return dict(case_id=c["case_id"],panel=g,scenario_id=c["scenario_id"],target_id=c["target_id"],
        first_local_edit=times[0] if times else None,first_changed_request_s=act,first_changed_execution_s=step,
        earlier_execution_drift=step is not None and (act is None or step<act),
        same_certified_sequence=signature(b)==signature(x),
        same_states=[i[:6] for i in b["steps"]]==[i[:6] for i in x["steps"]],
        v2=bs["failure_category"],predict=xs["failure_category"],
        gain=int(xs["hit"])-int(bs["hit"]),delta_G=xs["G"]-bs["G"],
        attempts_v2=bs["evidence_stats"]["oracle_attempts"],attempts_predict=xs["evidence_stats"]["oracle_attempts"])


def verify(p,out,identity,expected_ledger):
    meta=unpack((p/"identity.json").read_bytes())
    spec=m.check_spec(meta["protocol"])
    done=json.loads((p/"done.json").read_bytes())
    require(identity==digest(meta)==done["identity_sha256"] and done["status"]=="VERIFIED",
            "not finished or identity mismatch")
    rows,ledger=load(p/"ledger.json.gz",identity,"ledger")
    require(ledger==done["ledger_sha256"]==expected_ledger,"ledger hash mismatch")
    wanted={(c["case_id"],a) for c,g,a in m.schedule(spec)}
    require(len(rows)==len(wanted)==len(list(p.glob("flights/*/*.json.gz")))==180,"denominator")
    index={(r["case_id"],r["arm"]):r for r in rows}
    require(set(index)==wanted,"missing arm")
    timing={}
    for name in ("fly","verify"):
        log=[unpack(x) for x in (p/(name+".jsonl")).read_bytes().splitlines()]
        require(len(log)==180 and all("error" not in ev and ev["verify"]==(name=="verify") and
                ev["cached"]==(name=="verify") for ev in log), "partial or resumed run")
        events={(ev["case_id"],ev["arm"]):ev["row"] for ev in log}
        require(encode(sorted(events.values(),key=lambda r:(r["panel"],r["case_id"],r["arm"])))==encode(rows)
                and set(events)==wanted,"log mismatch")
        timing[name]=dict(workers=len({ev["pid"] for ev in log}),first=log[0]["timestamp"],last=log[-1]["timestamp"])
    epochs=[]
    cross=[]
    for entry in spec["tasks"]:
        c,g=entry["case"],entry["panel"]
        triple={}
        for a in spec["arms"]:
            f=p/"flights"/c["case_id"]/(a+".json.gz")
            x,sig=load(f,identity,m.key(c,g,a))
            r=m.extract(c,g,a,x,sig)
            _validate(r)
            require(encode(r)==encode(index[c["case_id"],a]),"flight inconsistent with ledger")
            triple[a]=x
        epochs.extend(decisions(g,c,triple["predict"]))
        cross.append(first_pair(g,c,triple["bounded"],triple["predict"]))
    for filename,data in (("all_flights",rows),("prediction_decisions",epochs),("execution_pairs",cross)):
        csvfile(out/(filename+".csv"),data,list(data[0]))
    stats=summarize(rows,out)
    put(out/"audit.json",encode(dict(receipts=len(rows),paired=len(cross),epochs=len(epochs),
         job=done,timing=timing,comparisons=stats)))
    print("verified",len(rows),len(cross),len(epochs),len(stats),timing)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("results",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("identity")
    ap.add_argument("ledger")
    a=ap.parse_args()
    verify(a.results,a.out,a.identity,a.ledger)
