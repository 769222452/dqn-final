"""Audit the change from the eighth to the ninth student without fitting or evaluating any model."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import json
import numpy as np

from experiments.v4r.paired_outcome_study.cohorts import load_archive,diagnose
from experiments.v4r.teacher_pairs32_20261216.protocol import check
from .design import locked,INDEX

HIT="COMPLETED_HIT"
MISS="COMPLETED_MISS"


def category(r):
    if r[1]!=MISS:
        return r[1]
    d,v=abs(r[3])>5,abs(r[4])>25
    check(d or v,"incorrect failure category")
    return "BOTH" if d and v else ("RANGE" if d else "SPEED")


def write_csv(path,rows):
    with path.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path,x):
    with path.open("x",encoding="utf-8") as f:
        json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)


def summary(rows):
    paired={}
    for r in rows:
        paired.setdefault(r["scenario"],[]).append(int(r["V8_hit"])-int(r["V9_hit"]))
    check(len({len(v) for v in paired.values()})==1,"incomplete scenario blocks")
    v=np.asarray([np.mean(paired[k]) for k in sorted(paired)])
    ref=np.random.default_rng(703).choice(v,size=(10000,len(v))).mean(axis=1)
    result=dict(n=len(rows),scenarios=len(v),counts=dict(Counter(r["movement"] for r in rows)),
                hit_delta_v8_minus_v9=float(v.mean()),interval=np.quantile(ref,[.025,.975]).tolist())
    for idx in ("V8","V9"):
        result[idx]=dict(outcomes=dict(Counter(r[idx+"_outcome"] for r in rows)),
                         G=float(np.mean([r[idx+"_G"] for r in rows])))
    for side,col in (("lost","V9"),("recovered","V8")):
        sub=[r for r in rows if r["movement"]==side]
        z=[r[col+"_z"] for r in sub if r[col+"_z"] is not None]
        result[side]=dict(n=len(sub),prior_success=sum(x["hits_before_v8"]>0 for x in sub),
                          misses=dict(Counter(x[col+"_detail"] for x in sub)),
                          error_bins=[sum(x<=1.25 for x in z),sum(1.25<x<=2 for x in z),sum(x>2 for x in z)])
    return result


def compare(a):
    rows=[]
    for key in sorted(a.key):
        h8,h9=(a.m[g][key][1]==HIT for g in (8,9))
        movement={ (False,False):"neither",(True,True):"retained",
                   (True,False):"lost",(False,True):"recovered"}[h8,h9]
        history=[x[key][1]==HIT for x in a.m[1:8]]
        item=dict(case=key,scenario=a.key[key],stratum=key[-1],fold=a.fold[key],
                  movement=movement,hits_before_v8=sum(history),
                  V3_to_V8_consistent=all(history[2:]) and h8)
        for j in (8,9):
            r=a.m[j][key]
            attrs=dict(outcome=r[1],detail=category(r),hit=r[1]==HIT,G=r[2],
                       dD_km=r[3],dV_mps=r[4],elapsed_s=r[5],switches=r[6],t_end=r[7],margin=r[8],
                       z=max(abs(r[3])/5,abs(r[4])/25) if r[1] in (HIT,MISS) else None)
            item.update({f"V{j}_"+k:x for k,x in attrs.items()})
        rows.append(item)
    check(len(rows)==800 and len({r["scenario"] for r in rows})==400,"denominator")
    groups={"all":rows}
    for field in ("stratum","fold"):
        for level in sorted({r[field] for r in rows}):
            groups[level]=[r for r in rows if r[field]==level]
    return rows,{k:summary(v) for k,v in groups.items()}


def check_panel(a):
    groups={x["case"]:x for x in diagnose(a)["rows"]}
    rows,_=locked()
    for p in rows:
        k,b=p["case"],p["reference"]
        check(a.fold[k]==a.fold[b]=="fit" and a.key[k]==p["scenario"] and a.key[b]==p["other_scenario"],
              "wrong fold or scene")
        check(groups[k]["group128"] and not groups[k]["teacher_hit"] and not groups[k]["fixed_any"],
              "not an unresolved task")
        check(a.m[8][k][1]==MISS and a.m[8][b][1]==HIT,"wrong paired outcomes")
        z=min(max(abs(t[k][3])/5,abs(t[k][4])/25) for t in a.m+a.f if t[k][1]==MISS)
        check((1<z<=2)==(p["diagnostic_bin"]=="near"),"wrong distance group")


def run(archive,out):
    a=load_archive(archive)
    check(next(x for x in a.meta["batches"] if x["arm"]=="morph" and
               x["index"]==8)["source"]["index"]==INDEX,"different archived index")
    check_panel(a)
    rows,report=compare(a)
    out.mkdir(exist_ok=False)
    write_csv(out/"history800.csv",rows)
    write_csv(out/"changes.csv",[r for r in rows if r["movement"] in ("lost","recovered")])
    save_json(out/"changes.json",dict(experiment=a.meta["experiment"],source=a.meta["commit"],
              indices={str(x["index"]):x["source"] for x in a.meta["batches"] if x["arm"]=="morph"},
              bootstrap_seed=703,repetitions=10000,unit="whole_scenario",groups=report))
    print(report["all"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run(args.archive,args.out)
