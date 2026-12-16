"""Corroborate the experimental panel with descriptive R9 imitation evidence."""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import numpy as np

from .protocol import check, read, sha, PANEL_FILE
from .audit import unzip

R9 = "e93a2acc2f8c9dc0b2f24acbb934b69b58c32f8817996a01dcc1cd7e43853e48"


def descriptive(cases, labels):
    """One observation at j=0, then only qualified changes. No post hoc imputation."""
    keys=sorted(cases)
    later=[labels[k][1:] for k in keys if len(labels[k])>1]
    z=[x for t in later for x in t]
    result=dict(cases=len(keys), with_change=len(later),changes=len(z),
                initial_mse=float(np.mean([labels[k][0]["sq"] for k in keys])),
                initial_exact=sum(labels[k][0]["eq"] for k in keys))
    for which,xs in (("all",z),("first",[t[0] for t in later])):
        if not xs:
            result[which]=None
            continue
        result[which]=dict(n=len(xs),same_direction=sum(x["proj"]>0 for x in xs),
                           closer_than_keep=sum(x["sq"]<x["energy"] for x in xs),
                           clipped=sum(x["clipped"] for x in xs),
                           error_ratio=sum(x["sq"] for x in xs)/sum(x["energy"] for x in xs),
                           exactly_equal=sum(x["eq"] for x in xs))
    if later:
        result["mean_case_direction"]=float(np.mean([np.mean([x["proj"]>0 for x in t]) for t in later]))
    return result


def prior_counts(prior, labels, ids):
    """Count matching observations AND targets for the same case in the actual fit pool."""
    meta=read(prior/"complete.json")
    path=prior/"label_audit.csv.gz"
    check(sha(path.read_bytes())==meta["artifacts"][path.name],"changed fitting ledger")
    matched=Counter()
    observations=Counter()
    with gzip.open(path,"rt",encoding="utf8") as f:
        for row in csv.DictReader(f):
            k=row["case"]
            if k not in ids or row["disposition"]!="fit":
                continue
            check(row["fold"]=="fit" and 0<=int(row["collection"])<=8,"fold/round drift")
            j=int(row["role"]=="correction")
            if len(labels[k])<=j:
                continue
            if row["observation_sha"]==labels[k][j]["obs"]:
                observations[k,j]+=1
                if row["target_sha"]==labels[k][j]["target"]:
                    matched[k,j]+=1
    return matched,observations


def support(prior, r9file, report):
    labels=unzip(r9file, R9)
    meta=read(prior/"complete.json")
    src=prior/"training_cases.csv"
    check(sha(src.read_bytes())==meta["artifacts"][src.name],"case ledger changed")
    with src.open(encoding="utf-8-sig",newline="") as f:
        groups={r["case"]:r for r in csv.DictReader(f)}
    check(set(labels)==set(groups) and len(groups)==800,"incomplete R9 evidence")
    hard={k for k,x in groups.items() if x["group128"]=="True"}
    panel={r["case"] for r in read(prior/"audit_panel.json",PANEL_FILE)["rows"]}
    check(len(hard)==128 and len(hard&panel)==14,"panel drift")
    check(all(groups[k]["fold"]=="fit" for k in panel),"unexpected held case")
    matched,obs=prior_counts(prior,labels,panel)
    result={k:descriptive(ids,labels) for k,ids in (
        ("historical128",hard),("included14",hard & panel),("complement114",hard-panel),
        ("history_ever_success",{k for k,x in groups.items() if int(x["history_hits"])>0}))}
    for c in ("fit","holdout"):
        result[c]=descriptive({k for k in hard if groups[k]["fold"]==c},labels)
    rows=[]
    for pair in report["rows"]:
        k=pair["case"]
        j=int(pair["slot"]=="correction")
        if pair["status"]=="NO_QUALIFIED_CHANGE":
            check(len(labels[k])==1,"eligible correction was missed")
            continue
        if not pair["valid"]:
            continue
        rec=labels[k][j]
        check(rec["index"]*48==pair["t"] and rec["clipped"]==pair["clipped"],"misaligned position")
        rows.append(dict(case=k,slot=pair["slot"],hard=pair["hard"],t=pair["t"],
                         equal=rec["eq"],clipped=rec["clipped"],
                         fitting_observation_matches=obs[k,j],fitting_label_matches=matched[k,j],
                         rmse=math.sqrt(rec["sq"]),
                         positive_projection=rec["proj"]>0 if j else None,
                         closer_than_keep=rec["energy"]>rec["sq"] if j else None,
                         teacher_vs_student=pair["teacher_vs_student"]["delta_G"],
                         teacher_vs_keep=pair.get("teacher_vs_keep",{}).get("delta_G"),
                         kept_vs_student=pair.get("keep_vs_student",{}).get("delta_G"),
                         timing=pair["teacher_vs_student"]["timing"],
                         rescued=pair["teacher_vs_student"]["rescued"],
                         lost=pair["teacher_vs_student"]["lost"]))
    result["paired_14"]={}
    for slot in ("initial","correction"):
        batch=[r for r in rows if r["hard"] and r["slot"]==slot]
        result["paired_14"][slot]=dict(n=len(batch), exact=sum(r["equal"] for r in batch),
            prior_matches=dict(Counter(r["fitting_label_matches"] for r in batch)),
            prior_observations=dict(Counter(r["fitting_observation_matches"] for r in batch)),
            positive_projection=sum(r["positive_projection"] is True for r in batch),
            closer_than_keep=sum(r["closer_than_keep"] is True for r in batch))
    return dict(measurements=result, paired=rows)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    for field in ("prior","labels","report","out"):
        p.add_argument("--"+field,required=True,type=Path)
    args=p.parse_args()
    doc=support(args.prior,args.labels,read(args.report))
    with args.out.open("x",encoding="utf8") as f:
        json.dump(doc,f,ensure_ascii=False,allow_nan=False,indent=2)
    print(doc["measurements"]["paired_14"])
