"""Recheck all four cells of each selected pair against logged 3 s execution and training receipts."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from experiments.v4r.paired_admission_20261216 import actors
from experiments.v4r.paired_admission_20261216.contract import CFG,RULES,LABEL,Q
from experiments.v4r.teacher_pairs32_20261216.protocol import (
    check,compare_baseline,CONFIG,TRAIN,read,sha,dump)
from experiments.v4r.teacher_pairs32_20261216.analysis import validate_endpoint
from experiments.v4r.teacher_pairs32_20261216.audit import unzip
from target_rl.v4r import policy_control as pc
from .history import HIT,MISS,save_json,write_csv
from .design import locked,schedule,verify_ledger,classify,BIND,SPEC,POLICY

EXECUTION_SOURCE="84e48e62c14caa47d18f3d43c123316873d39f8c"
TEACHER="b184be53c83a1b6bac61a7d4d8d68b240913cb302ff616d40f43d1fcb4a1abf9"
TABLE="b584ee286ee0b91b5bbf24de922cc2977ae7733614f0e78a051875d80e92d8f0"
END_FIELDS=("G","failure_category","hit","t_end","dD_km","dV_mps","range_km","V_end","min_margin",
            "n_switches","physical_violation","wall_s","reason")


def verify(data,c):
    r=data["row"]
    ctrl=r["controller"]
    check(r["case_id"]==c["case_id"] and ctrl["kind"]==r["method"]==LABEL
          and ctrl["policy_sha256"]==POLICY and ctrl["teacher_sha256"]==TEACHER
          and ctrl["certifier_q_margin"]==Q and ctrl["morph"] is True and ctrl["geometry"] is None,
          "wrong actor or case")
    check(data["start_index"]==1262 and sha(dump(data["certified_cl_values"]))==TABLE,"action table")
    validate_endpoint(r)
    actors.audit.check_row(r,c,CFG,*actors.audit.validate_paired_config(CFG))
    actors._check_requests(data,True)
    actors._check_steps(data,True,SimpleNamespace(start=1262,db=SimpleNamespace(ids=range(2091)),
                                                cl_actions=data["certified_cl_values"]))
    check(ctrl["cycles"]==ctrl["teacher_cycles"]==len(data["labels"])==
          len(data["plans"])==(len(data["steps"])+15)//16,"record length")
    for j,((t,u),(obs,raw,target,status,detail)) in enumerate(zip(data["plans"],data["labels"])):
        check(t==48*j and obs[-6:]==(data["plans"][j-1][1] if j else pc.U0.tolist()),"state or memory")
        actors._plan(u,True)
        pc.validate_label_record(np.array(obs),np.array(raw),np.array(target),status,detail,initial=(j==0))
    return r


def collect(root,index_sha,archive,train):
    from experiments.v4r.paired_outcome_study.cohorts import load_archive
    from .history import check_panel
    data=read(root/"manifest.json")
    idx=read(root/"index.json",index_sha)
    check(sha(dump({k:v for k,v in data.items() if k!="id"}))==data["id"]==idx["id"] and
          data["spec"]==SPEC and data["source"]==EXECUTION_SOURCE and data["physical"]==RULES["physical"]
          and data["teacher"]==TEACHER and data["policy"]==POLICY
          and sha(dump(CFG))==sha(dump(data["config"]))==CONFIG,"different protocol")
    for k,h in data["scripts"].items():
        check(k in ("__init__.py","design.py","run.py") and
              sha((Path(__file__).parent/k).read_bytes())==h,"collector changed")
    a=load_archive(archive)
    check_panel(a)
    train_cases=read(train)
    check(sha(dump(train_cases))==TRAIN==data["training"],"training cohort drift")
    pairs,plan=locked()
    tasks=schedule(pairs,plan,{x["case_id"]:x for x in train_cases},
                   [k[:-2] for k in a.key if a.fold[k]=="holdout"])
    check(data["tasks"]==tasks and set(data["baselines"])==
          {k for k,t in tasks.items() if t["inputs"]["role"]=="replay"},"changed pairs")
    verify_ledger(idx["rows"],tasks)
    for name,expected in (("records",tasks),("reference",data["baselines"])):
        check({p.name for p in (root/name).iterdir()}=={k+".json.gz" for k in expected},"unexpected files")
    rows={}
    for receipt in idx["rows"]:
        name=receipt["key"]
        task=tasks[name]
        c=task["case"]
        obj=unzip(root/"records"/(name+".json.gz"),receipt["sha256"])
        check(obj["receipt"]=={k:v for k,v in receipt.items() if k!="sha256"} and
              receipt["experiment"]==data["id"],"receipt mismatch")
        d=obj["data"]
        r=verify(d,c)
        check((r["failure_category"],r["hit"],r["G"])==(receipt["outcome"],receipt["hit"],receipt["G"]),
              "receipt endpoint")
        refsha=data["baselines"].get(name)
        diff=None
        if refsha:
            src=unzip(root/"reference"/(name+".json.gz"),refsha)
            old=src["data"]
            check(sha(dump(old))==src["sha256"] and old["batch"]==BIND and
                  old["case_sha256"]==task["case_sha"],"historical reference")
            hist=verify(old,c)
            ref=a.m[8][c["case_id"]]
            check([hist[x] for x in ("failure_category","G","dD_km","dV_mps","wall_s",
                                      "n_switches","t_end","min_margin")]==ref[1:],"prior training summary")
            diff=compare_baseline(d,old,0)
            if old["steps"]!=d["steps"]:diff.append("steps")
        check(receipt["differences"]==diff and receipt["reference"]==refsha,"replay audit inconsistency")
        rows[name]=dict(key=name,slot=task["slot"],**{k:v for k,v in task["inputs"].items() if k!="new_status"},
                        **{k:r[k] for k in END_FIELDS},dv_offset=c["scenario"]["dv"],
                        replay_matched=None if diff is None else not diff,
                        differing_fields=",".join(diff or []),sha256=receipt["sha256"])
    return data,idx,pairs,rows


def analyze_pair(p,records):
    n=p["pair"]
    v={side:records[n+"_"+side] for side in SPEC["slots"]}
    reproduced=all(v[key]["replay_matched"] for key in ("HH","CC"))
    if reproduced:
        check(v["HH"]["failure_category"]==MISS and v["CC"]["hit"],"unexpected original outcomes")
    pattern=classify(v["HC"]["hit"],v["CH"]["hit"],reproduced)
    fields={k+"_"+field:r[field] for k,r in v.items() for field in
            ("hit","failure_category","G","t_end","dD_km","dV_mps","min_margin","n_switches","dv_offset")}
    return dict(**p,reproduced=reproduced,pattern=pattern,**fields)


def aggregate(sub):
    counts=Counter(r["pattern"] for r in sub)
    ok=[r for r in sub if r["reproduced"]]
    summary=dict(n=len(sub),comparable=len(ok),patterns=dict(counts))
    for slot in SPEC["slots"]:
        rows=[v for v in sub if v[slot+"_failure_category"] in (HIT,MISS)]
        summary[slot]=dict(hits=sum(x[slot+"_hit"] for x in sub),
                           counts=dict(Counter(r[slot+"_failure_category"] for r in sub)),
                           mean_G=float(np.mean([r[slot+"_G"] for r in sub])),
                           completed=len(rows),
                           abs_dD=float(np.mean([abs(x[slot+"_dD_km"]) for x in rows])) if rows else None,
                           abs_dV=float(np.mean([abs(x[slot+"_dV_mps"]) for x in rows])) if rows else None)
    opposite=[r for r in ok if (r["HH_dv_offset"]<0)!=(r["CC_dv_offset"]<0)]
    summary["offset_pairs"]=len(opposite)
    summary["offset_counts"]={str(neg):sum(x[s+"_hit"] for x in opposite for s in SPEC["slots"]
                                    if (x[s+"_dv_offset"]<0)==neg) for neg in (True,False)}
    # Change in the preselected difficult target after replacing its entire environment.
    z=[v["HC_G"]-v["HH_G"] for v in ok]
    summary["difficult_delta"]=dict(up=sum(d>0 for d in z),same=sum(d==0 for d in z),
               down=sum(d<0 for d in z),mean=float(np.mean(z)) if z else None)
    return summary


def audit(args):
    m,ix,design,ledger=collect(args.root,args.index,args.archive,args.train)
    units=[analyze_pair(p,ledger) for p in design]
    blocks={"all":units}
    for field in ("stratum","diagnostic_bin"):
        for value in sorted({p[field] for p in units}):
            blocks[value]=[p for p in units if p[field]==value]
    detail={k:aggregate(sub) for k,sub in blocks.items()}
    summary=dict(id=m["id"],index=args.index,source=m["source"],seconds=ix["elapsed_s"],
                 n=len(ledger),workers=m["workers"],matched=sum(v["replay_matched"] is True for v in ledger.values()),
                 groups=detail,policy=m["policy"],config=CONFIG,training=TRAIN,physical=m["physical"])
    args.out.mkdir(exist_ok=False)
    write_csv(args.out/"outcomes96.csv",[ledger[k] for k in m["tasks"]])
    write_csv(args.out/"contrasts24.csv",units)
    save_json(args.out/"summary.json",summary)
    print("VERIFIED",summary["id"],summary["n"],summary["matched"],detail["all"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","archive","train","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--index",required=True)
    audit(p.parse_args())
