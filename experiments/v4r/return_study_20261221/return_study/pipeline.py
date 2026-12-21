"""Fit on the designated split, freeze, then compare closed feedback on fresh panels."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import time

from app.admission import compare
from app.contract import RULES, P

from . import learn, runner
from .identity import HERE, seal
from .records import digest, encode, load, put, require, sha, store


def plan():
    admission=RULES["admission"].copy()
    admission["confidence"]=1-(1-admission["confidence"])/(P["maximum_generations"]-1)
    return dict(schema="return-eval/1",seed=17,threshold=0.,methods=list(runner.ROLES),
                admission=admission,reference="v1",anchor="v12",candidate="ensemble",
                gate_only_if="full: positive holdout vs anchor and both controls, no safety regression",
                sources={p.name:sha(p.read_bytes()) for p in
                         [HERE/"learn.py",HERE/"pipeline.py",HERE.parent/"run.py"]})


def learn_once(folder, identity, data, sig, protocol, verify_only):
    rows={s:[x for x in data["rows"] if x["split"]==s] for s in runner.SPLITS}
    require(all(rows.values()),"no reached decisions in a required fold")
    key=dict(protocol=digest(protocol),labels=sig)
    loc=folder/"selectors.json"
    if not loc.exists():
        require(not verify_only,"missing frozen bundle")
        start=time.perf_counter()
        model=learn.fit(rows["fit"],identity,seed=protocol["seed"],threshold=protocol["threshold"])
        store(loc,identity,key,dict(bundle=model,fit_seconds=time.perf_counter()-start))
    checkpoint,_=load(loc,identity,key)
    model=learn.verify(checkpoint["bundle"],identity)
    require(model["fit"]["receipts"]==sorted(r["record_sha256"] for r in rows["fit"])
            and model["seed"]==protocol["seed"] and model["threshold"]==protocol["threshold"],
            "different fitted rows or settings")
    result=learn.evaluate(model,rows["holdout"],identity)
    return model, result, checkpoint["fit_seconds"]


def evidence(model, report):
    """Prospective screen before spending two full independent panels."""
    test=report["methods"]["ensemble"]
    reasons=[]
    if not all(model["signs"][k]>0 for k in ("positive","negative")):
        reasons.append("ONE_SIDED_TRAINING")
    if test["net_hits"]<=0 or test["avg_advantage"]<=0:
        reasons.append("NO_PAIRED_IMPROVEMENT")
    if test["ci95"] is None or test["ci95"]["avg_advantage"][0]<=0:
        reasons.append("RETURN_UNCERTAIN")
    for cat in sorted(learn.FAILURES):
        if test["selected_counts"].get(cat,0)>test["baseline_counts"].get(cat,0):
            reasons.append(cat+"_INCREASED")
    for name in ("mean","ridge"):
        item=report["pairwise"]["ensemble_minus_"+name]
        if item["avg_advantage"]<=0 or item["net_hits"]<0:
            reasons.append("NO_EDGE_OVER_"+name.upper())
    return reasons


def outcome(rows):
    require(rows,"empty comparison")
    n=len(rows)
    completed=[r for r in rows if r["failure_category"].startswith("COMPLETED_")]
    def mean(items,k,absolute=False):
        return math.fsum(abs(x[k]) if absolute else x[k] for x in items)/len(items) if items else None
    return dict(n=n,hits=sum(r["hit"] for r in rows),mean_G=mean(rows,"G"),
                categories=dict(Counter(r["failure_category"] for r in rows)),
                n_completed=len(completed),range_mae_completed_km=mean(completed,"dD_km",True),
                speed_mae_completed_mps=mean(completed,"dV_mps",True),
                mean_switches=mean(rows,"n_switches"),mean_seconds=mean(rows,"wall_s"))


def closed(records,cases,protocol):
    groups={k:[r["row"] for r in records if r["role"]==k] for k in runner.ROLES}
    require(len(records)==len(cases)*len(groups) and
            len({r["record_sha256"] for r in records})==len(records), "incomplete evaluation")
    decisions={}
    for ref in runner.ROLES[:-1]:
        decisions[ref]=compare(groups[ref],groups["ensemble"],cases,rule=protocol["admission"])
    lookup={c["case_id"]:c["area"] for c in cases}
    table={}
    for name,group in groups.items():
        table[name]=dict(overall=outcome(group),
                         by_area={m:outcome([r for r in group if lookup[r["case_id"]]==m])
                                  for m in sorted(set(lookup.values()))},
                         changes=sum(step[1]!=0 for r in records if r["role"]==name
                                     for step in r["choices"]))
    return dict(metrics=table,ensemble_vs=decisions)


def eligible(profile, reasons, gate):
    if profile!="full":
        return "ENGINEERING_ONLY"
    if reasons:
        return "HOLDOUT_STOP"
    if gate is None:
        return "NOT_EVALUATED"
    if not all(gate["ensemble_vs"][k]["accepted"] for k in ("v1","v12")):
        return "RETAIN_INCUMBENT"
    if not all(gate["ensemble_vs"][k]["delta_G"]>0 and
               gate["ensemble_vs"][k]["net_hits"]>=0 for k in ("ridge","mean")):
        return "NO_ADVANTAGE_OVER_CONTROLS"
    return "ELIGIBLE_FOR_REVIEW"


def shifts(data):
    table={}
    for s in runner.SPLITS:
        alt=[r for r in data["rows"] if r["split"]==s and r["action"]!=0]
        effects=[r["effects"] for r in alt]
        table[s]=dict(parents=sum(r["split"]==s for r in data["parents"]),
                      missing=sum(r["split"]==s for r in data["unreached"]),
                      n_alternatives=len(alt),
                      command_changed=sum(e["target_changed"] for e in effects),
                      first_commit_changed=sum(e["first_commit_changed"] for e in effects),
                      first_interval_changed=sum(e["first_interval_changed"] for e in effects),
                      delayed=sum(e["first_difference_s"] is not None and
                                  e["first_difference_s"]>=12 for e in effects),
                      unchanged=sum(e["first_difference_s"] is None for e in effects),
                      positive=sum(e["delta_return"]>0 for e in effects),
                      negative=sum(e["delta_return"]<0 for e in effects),
                      zero=sum(e["delta_return"]==0 for e in effects))
    return table


def execute(a):
    folder=a.out.resolve()
    verify=a.stage=="verify"
    protocol=plan()
    spec,identity=seal(folder,a.profile,a.policies)
    if verify:
        require((folder/"summary.json").exists(),"missing final report")
    put(folder/"protocol.json",encode(dict(identity=identity,protocol=protocol)))
    print(identity,flush=True)
    data,sig=runner.run(folder,identity,a.workers,verify_only=verify or a.stage=="evaluate")
    if a.stage=="collect":
        return
    model,report,seconds=learn_once(folder,identity,data,sig,protocol,verify)
    reasons=evidence(model,report)
    result=dict(identity=identity,profile=a.profile,protocol_sha256=digest(protocol),labels=sig,
                selector=model["sha256"],fit_seconds=seconds,signs=model["signs"],
                shifts=shifts(data),holdout=report,screen_reasons=reasons,
                incumbent="v1",promoted=False)
    put(folder/"offline.json",encode(result))
    print("Holdout screen:",reasons,flush=True)
    if a.stage=="fit":
        return
    panels={}
    if not reasons or a.profile!="full":
        for s in ("dev","gate"):
            records=runner.run(folder,identity,a.workers,bundle=model,split=s,verify_only=verify)
            panels[s]=closed(records,spec["cases"][s],protocol)
            target=folder/(s+".json.gz")
            if verify:
                require(target.exists(),"missing evaluation")
            panels[s]["ledger"]=store(target,identity,dict(split=s,selector=model["sha256"]),records)
    result.update(panels=panels,decision=eligible(a.profile,reasons,panels.get("gate")))
    put(folder/"summary.json",encode(result))
    print(result["decision"],flush=True)
    return result
