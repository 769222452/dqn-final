"""Run only the frozen 96-case schedule. Complete data plus independently hashed replay sources."""
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import time
import traceback

from experiments.v4r.paired_admission_20261216 import actors
from experiments.v4r.paired_admission_20261216.contract import CFG,LABEL,ROOT,RULES,runtime,teacher_model
from experiments.v4r.teacher_pairs32_20261216.protocol import (
    CONFIG,TRAIN,compare_baseline,check,read,sha,dump)
from experiments.v4r.teacher_pairs32_20261216.run import save,load
from target_rl import config
from target_rl.plan_identity import content_hash,dependency_manifest,runtime_versions
from target_rl.v4r import policy_control as pc
from .design import SPEC,FILE,POLICY,INDEX,BIND,locked,schedule,verify_ledger


def get_model(path):
    m=pc.verify_policy(read(path,FILE),cfg=CFG)
    check(content_hash(config.load())==content_hash(CFG)==CONFIG and m["sha256"]==POLICY
          and m["seed"]==17 and m["n_flights"]==6400 and m["drag_model"]["sha256"]==teacher_model()["sha256"]
          and [x["round"] for x in m["fit_identity"]["plan_data"]]==list(range(8)),
          "wrong configuration, model or lineage")
    return m


def prepare(args):
    deps=dependency_manifest(CFG,ROOT,active_only=True)
    check(deps["sha256"]==RULES["physical"] and deps["candidate_count"]==2091 and
          deps["candidate_mode"]=="all" and CFG["chain"]["true_ocp_fallback"] and
          not deps["runtime"]["safety_options"]["lookahead_enabled"], "runtime dependencies")
    history=args.history
    training=read(history/"app/train.json")
    check(len(training)==800 and content_hash(training)==TRAIN,"wrong cohort")
    folder=history/"results/morph"
    model=folder/"policy_v08.json"
    m=get_model(model)
    archive=folder/"round_08"
    index=read(archive/"index.json",INDEX)
    binding=read(archive/"binding.json")
    check(binding["binding"]==index["binding"]==BIND and binding["actor"]==POLICY and
          content_hash({k:v for k,v in binding.items() if k!="binding"})==BIND,"wrong archive")
    refs={v["case_id"]:v for v in index["records"]}
    check(len(refs)==len(index["records"])==800,"archive keys")
    pairs,plan=locked()
    tasks=schedule(pairs,plan,{x["case_id"]:x for x in training},m["holdout_scenarios"])
    sources={}
    for key,r in tasks.items():
        if r["inputs"]["role"]!="replay":
            continue
        k=r["case"]["case_id"]
        item=refs[k]
        check(item["failure_category"]==r["inputs"]["old_status"],"original result mismatch")
        sources[key]=item["record_sha256"]
    check(len(sources)==48,"missing baselines")
    ident=dict(spec=SPEC,source=args.source,config=CFG,training=TRAIN,physical=deps["sha256"],
               policy=POLICY,teacher=m["drag_model"]["sha256"],workers=args.workers,version=runtime_versions(),
               scripts={p.name:sha(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")},
               tasks=tasks,baselines=sources)
    ident["id"]=sha(dump(ident))
    return model,archive,ident


def init(out,model,eid):
    global MODEL,DEST,EID
    MODEL,DEST,EID=get_model(model),out,eid
    runtime()


def evaluate(key,r,source,expected):
    start=time.monotonic()
    case=r["case"]
    ref=None
    if expected:
        original=source/"records"/(case["case_id"]+".json.gz")
        old=load(original,expected)
        ref=old["data"]
        check(old["sha256"]==sha(dump(ref)) and ref["case_sha256"]==content_hash(case)==r["case_sha"]
              and ref["batch"]==BIND,"invalid original association")
        actors.validate_record(ref,case,LABEL,POLICY,True)
        with (DEST/"reference"/(key+".json.gz")).open("xb") as f:
            b=original.read_bytes()
            check(sha(b)==expected,"reference changed")
            f.write(b)
    # Original collection used a shadow teacher. No update or action substitution.
    d=actors.fly(case,LABEL,MODEL,True)
    row=actors.validate_record(d,case,LABEL,POLICY,True)
    diff=None
    if ref is not None:
        diff=compare_baseline(d,ref,0)
        if d["steps"]!=ref["steps"]:
            diff.append("steps")
    receipt=dict(key=key,experiment=EID,case_sha=r["case_sha"],slot=r["slot"],pair=r["pair"],
                 outcome=row["failure_category"],hit=row["hit"],G=row["G"],reference=expected,
                 differences=diff,seconds=time.monotonic()-start)
    h=save(DEST/"records"/(key+".json.gz"),dict(receipt=receipt,data=d))
    return dict(receipt,sha256=h)


def run(args):
    t=time.monotonic()
    check(1<=args.workers<=min(44,len(os.sched_getaffinity(0))),"affinity")
    model,archive,m=prepare(args)
    dest=args.out
    dest.mkdir(exist_ok=False)
    for directory in ("records","reference"):
        (dest/directory).mkdir()
    save(dest/"manifest.json",m)
    print("READY",m["id"],len(m["tasks"]),flush=True)
    pool=ProcessPoolExecutor(args.workers,mp_context=mp.get_context("spawn"),initializer=init,
                             initargs=(dest,model,m["id"]))
    rows=[]
    try:
        jobs={pool.submit(evaluate,key,r,archive,m["baselines"].get(key)):key for key,r in m["tasks"].items()}
        for f in as_completed(jobs):
            r=f.result()
            check(r["key"]==jobs[f],"task identity")
            rows.append(r)
            print("RETURN",len(rows),r["key"],r["slot"],r["outcome"],r["differences"],round(r["seconds"],2),
                  flush=True)
        verify_ledger(rows,m["tasks"])
        elapsed=time.monotonic()-t
        h=save(dest/"index.json",dict(id=m["id"],rows=rows,elapsed_s=elapsed))
        print("COMPLETE",h,elapsed,flush=True)
    except BaseException:
        save(dest/"error.json",dict(rows=rows,traceback=traceback.format_exc()))
        for worker in list((pool._processes or {}).values()):
            if worker.is_alive():
                worker.terminate()
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("history","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--source",required=True)
    p.add_argument("--workers",type=int,required=True)
    run(p.parse_args())
