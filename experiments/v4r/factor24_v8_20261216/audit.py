"""Independent review of all cells. No simulator, policy fitting or test-set access."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np

from experiments.v4r.paired_outcome_study.cohorts import load_archive,diagnose
from experiments.v4r.paired_admission_20261216 import actors
from experiments.v4r.paired_admission_20261216.contract import CFG,LABEL,RULES,Q
from experiments.v4r.teacher_pairs32_20261216.protocol import (
    check,read,dump,sha,compare_baseline,CONFIG,TRAIN)
from experiments.v4r.teacher_pairs32_20261216.analysis import validate_endpoint
from experiments.v4r.teacher_pairs32_20261216.audit import unzip
from experiments.v4r.v8_pairs96_20261216.audit import TEACHER,TABLE,END_FIELDS
from experiments.v4r.v8_pairs96_20261216.history import write_csv,save_json,check_panel,compare
from target_rl.v4r import policy_control as pc
from .design import MODELS,SPEC,FACTORS,plan,verify,v8
from .stats import stability,describe

COMMIT="fafb72daca7bfa0f0be6e6a28c7dd41e9cdb1f09"


def verify_record(d,c,v):
    r=d["row"]
    a=r["controller"]
    check(a["policy_sha256"]==MODELS[v][0] and a["teacher_sha256"]==TEACHER and
          r["case_id"]==c["case_id"] and a["kind"]==r["method"]==LABEL and
          a["geometry"] is None and a["morph"] is True and a["certifier_q_margin"]==Q,"identity")
    validate_endpoint(r)
    actors.audit.check_row(r,c,CFG,*actors.audit.validate_paired_config(CFG))
    check(sha(dump(d["certified_cl_values"]))==TABLE and d["start_index"]==1262,"table")
    actors._check_requests(d,True)
    actors._check_steps(d,True,SimpleNamespace(start=1262,db=SimpleNamespace(ids=range(2091)),
                                                cl_actions=d["certified_cl_values"]))
    check(a["cycles"]==a["teacher_cycles"]==len(d["plans"])==len(d["labels"])==
          (len(d["steps"])+15)//16,"trace")
    for j,((t,u),(x,raw,target,st,trace)) in enumerate(zip(d["plans"],d["labels"])):
        check(t==j*48 and x[-6:]==(pc.U0.tolist() if not j else d["plans"][j-1][1]),"memory")
        actors._plan(u,True)
        pc.validate_label_record(np.array(x),np.array(raw),np.array(target),st,trace,initial=not j)
    return r


def design_check(m,a,training):
    check(sha(dump({k:v for k,v in m.items() if k!="id"}))==m["id"] and m["source"]==COMMIT
          and m["spec"]==json.loads(dump(SPEC)) and m["physical"]==RULES["physical"]
          and m["teacher"]==TEACHER and sha(dump(m["config"]))==sha(dump(CFG))==CONFIG,"identity")
    for f,h in m["scripts"].items():
        check(f in ("run.py","design.py","__init__.py") and
              sha((Path(__file__).parent/f).read_bytes())==h,"source drift")
    check_panel(a)
    tasks=plan(training,{v:{k:r[1] for k,r in a.m[v].items()} for v in MODELS},
               [k[:-2] for k in a.key if a.fold[k]=="holdout"],CFG)
    check(set(m["tasks"])==set(tasks) and {k for k,t in tasks.items() if t["kind"]=="replay"}==
          set(m["baselines"]),"task set")
    local_mismatch=0
    fields={}
    for k,t in tasks.items():
        ref=m["tasks"][k]
        # Different builds of libm can change exp rounding. Compare field identities within each runtime.
        check(dict(t,field=ref["field"])==ref,"factor, parent or target mismatch")
        seed=t["case"]["scenario"]["seed"]
        local_mismatch+=int(t["field"]!=ref["field"])
        check(fields.setdefault(seed,ref["field"])==ref["field"],"same field seed has different hashes")
    check(len(fields)==len(set(fields.values())),"folded density realizations")
    return local_mismatch


def original_combinations(root,training,a):
    m=read(root/"manifest.json")
    ix=read(root/"index.json",SPEC["parent_index"])
    check(m["id"]==ix["id"]==SPEC["parent"]==sha(dump({k:v for k,v in m.items() if k!="id"})),
          "old v8 study")
    cases=v8.schedule(*v8.locked(),{x["case_id"]:x for x in training},
                      [k[:-2] for k in a.key if a.fold[k]=="holdout"])
    check(cases==m["tasks"],"prior plan drift")
    v8.verify_ledger(ix["rows"],cases)
    old={}
    for r in ix["rows"]:
        k=r["key"]
        b=unzip(root/"records"/(k+".json.gz"),r["sha256"])
        row=verify_record(b["data"],cases[k]["case"],8)
        check(row["hit"]==r["hit"] and row["G"]==r["G"] and not r["differences"],"bad prior receipt")
        old[k]=b["data"]
    return old


def collect(root,m,index,a):
    verify(index["rows"],m["tasks"])
    check(index["id"]==m["id"],"wrong result ledger")
    results={}
    for sub,names in [("reference",m["baselines"]),("records",m["tasks"])]:
        check({f.name for f in (root/sub).iterdir()}=={k+".json.gz" for k in names},"missing or extra files")
    for r in index["rows"]:
        k=r["key"]
        t=m["tasks"][k]
        c=t["case"]
        v=t["version"]
        b=unzip(root/"records"/(k+".json.gz"),r["sha256"])
        check(r["experiment"]==index["id"] and b["receipt"]=={n:x for n,x in r.items() if n!="sha256"},
              "untrusted receipt")
        d=b["data"]
        row=verify_record(d,c,v)
        check([row["G"],row["hit"],row["failure_category"]]==[r["G"],r["hit"],r["outcome"]],"wrong outcome")
        diff=None
        if t["kind"]=="replay":
            original=unzip(root/"reference"/(k+".json.gz"),m["baselines"][k])
            ref=original["data"]
            check(original["sha256"]==sha(dump(ref)) and ref["batch"]==MODELS[v][3] and
                  ref["case_sha256"]==t["case_sha"],"reference drift")
            hist=verify_record(ref,c,v)
            check([hist[x] for x in ("failure_category","G","dD_km","dV_mps","wall_s","n_switches",
                                     "t_end","min_margin")]==a.m[v][c["case_id"]][1:],"wrong reference")
            diff=compare_baseline(d,ref,0)
            if d["steps"]!=ref["steps"]:diff.append("steps")
        check(diff==r["differences"] and r["baseline"]==m["baselines"].get(k),"attribution drift")
        results[k]=d
    return results


def make_tables(m,index,records,old):
    jobs=[]; rows=[]
    receipts={r["key"]:r for r in index["rows"]}
    groups={x["pair"]:x for x in v8.locked()[0]}
    for k,t in sorted(m["tasks"].items()):
        d=records[k]
        v=d["row"]
        rec=receipts[k]
        attrs={x:v[x] for x in END_FIELDS}
        jobs.append(dict(job=k,version=t["version"],mode=t["kind"],case=v["case_id"],factor=t["factor"],
                         replay_diff=None if rec["differences"] is None else ",".join(rec["differences"]),
                         sha256=rec["sha256"],**attrs))
        if t["kind"]!="exchange":continue
        n,arm=t["pair"],t["arm"]
        basekey=t["original"]
        base=records[basekey]
        bb=base["row"]
        orig=old[n+"_"+arm*2]
        whole=old[n+"_"+arm+("C" if arm=="H" else "H")]["row"]
        stable=(not receipts[basekey]["differences"] and not compare_baseline(base,orig,0)
                and base["steps"]==orig["steps"])
        def actual(x):
            return [[part[f] for f in ("t","end","committed","certified_cl","source","target","switches")]
                    for part in x["execution"]]
        rows.append(dict(job=k,pair=n,arm=arm,layer=groups[n]["stratum"],distance_group=groups[n]["diagnostic_bin"],
                         original_case=bb["case_id"],other_case=t["donor"],factor=t["factor"],
                         base_ok=stable,base_G=bb["G"],base_hit=bb["hit"],base_outcome=bb["failure_category"],
                         whole_hit=whole["hit"],whole_G=whole["G"],delta_G=v["G"]-bb["G"],
                         execution_different=actual(d)!=actual(base),
                         trajectory_different=d["steps"]!=base["steps"],**attrs))
    return jobs,rows


def run(args):
    a=load_archive(args.archive)
    training=read(args.train)
    m=read(args.root/"manifest.json")
    ix=read(args.root/"index.json",args.index)
    dif=design_check(m,a,training)
    previous=original_combinations(args.previous,training,a)
    records=collect(args.root,m,ix,a)
    jobs,rows=make_tables(m,ix,records,previous)
    output=args.out
    rejected=[q["job"] for q in jobs if q["replay_diff"]]
    check(len(jobs)==368 and len(rows)==240,"denominator")
    factors,coverage,desc=describe(rows)
    from .evidence import reachability
    evidence,reach=reachability(a,coverage,records)
    flips,groups,allcases=stability(a)
    for r in flips:
        for v in (8,9):
            k=f'V{v}_'+r["case"]
            d=records[k]["row"]
            r[f"V{v}_replay_ok"]=k not in rejected
            r[f"V{v}_replay_outcome"]=d["failure_category"]
    _,hist=compare(a)
    summary=dict(id=m["id"],reachability=reach,source=COMMIT,index=args.index,plan_sha=sha(dump(m["tasks"])),
                 seconds=ix["elapsed_s"],count=len(records),workers=m["workers"],
                 outcomes=Counter(x["failure_category"] for x in jobs),
                 replay_count=len(m["baselines"]),different=rejected,
                 model_changes=len(flips),repeatable_changes=sum(r["V8_replay_ok"] and r["V9_replay_ok"] for r in flips),
                 native_field_digest_differences=dif,stable_anchors=sum(x["matched"] for x in coverage),
                 factors=factors,coverage=desc,stability=groups,comparison=hist,
                 fully_observed=not rejected and all(x["matched"] for x in coverage))
    output.mkdir(exist_ok=False)
    for name,ts in [("evidence128",evidence),("outcomes368",jobs),("one_factor240",rows),("coverage48",coverage),("changes43",flips),
                    ("streak_groups",groups),("historical_streaks",allcases)]:
        write_csv(output/(name+".csv"),ts)
    save_json(output/"summary.json",summary)
    print("AUDIT",summary["count"],summary["different"],summary["repeatable_changes"],dif,desc)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","index","archive","previous","train","out"):
        p.add_argument("--"+name,type=str if name=="index" else Path,required=True)
    run(p.parse_args())
