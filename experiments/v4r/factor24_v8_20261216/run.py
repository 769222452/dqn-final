"""Single, finite, fail-closed evaluation of the locked training panel."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
import os
from pathlib import Path
import time
import traceback

from experiments.v4r.paired_admission_20261216 import actors
from experiments.v4r.paired_admission_20261216.contract import CFG,ROOT,RULES,LABEL,runtime,teacher_model
from experiments.v4r.teacher_pairs32_20261216.protocol import (
    CONFIG,read,dump,sha,check,compare_baseline)
from experiments.v4r.teacher_pairs32_20261216.run import load,save
from target_rl import config
from target_rl.plan_identity import content_hash,runtime_versions,dependency_manifest
from target_rl.v4r import policy_control as pc
from .design import plan,verify,MODELS,SPEC,field_hash


def model(folder,v):
    identity,file_digest,_,_=MODELS[v]
    x=pc.verify_policy(read(folder/f"policy_v{v:02d}.json",file_digest),cfg=CFG)
    check(x["sha256"]==identity and x["seed"]==17 and x["n_flights"]==800*v
          and x["drag_model"]["sha256"]==teacher_model()["sha256"] and
          [r["round"] for r in x["fit_identity"]["plan_data"]]==list(range(v)),"unexpected model")
    return x


def prepare(arg):
    deps=dependency_manifest(CFG,ROOT,active_only=True)
    check(content_hash(config.load())==content_hash(CFG)==CONFIG and deps["sha256"]==RULES["physical"]
          and deps["candidate_mode"]=="all" and deps["candidate_count"]==2091
          and CFG["chain"]["true_ocp_fallback"] and not deps["runtime"]["safety_options"]["lookahead_enabled"],
          "changed physical contract")
    folder=arg.history/"results/morph"
    refs,held={},{}
    for v in (8,9):
        folder_v=folder/f"round_{v:02d}"
        policy,_,index_sha,binding=MODELS[v]
        index=read(folder_v/"index.json",index_sha)
        meta=read(folder_v/"binding.json")
        check(binding==index["binding"]==meta["binding"] and meta["actor"]==policy and
              content_hash({k:x for k,x in meta.items() if k!="binding"})==binding,"wrong batch")
        refs[v]={x["case_id"]:x for x in index["records"]}
        check(len(index["records"])==len(refs[v])==800,"archive denominator")
        held[v]=model(folder,v)["holdout_scenarios"]
    check(held[8]==held[9],"split changed")
    tasks=plan(read(arg.history/"app/train.json"),
               {v:{k:r["failure_category"] for k,r in table.items()} for v,table in refs.items()},
               held[8],CFG)
    digests={k:refs[t["version"]][t["case"]["case_id"]]["record_sha256"]
             for k,t in tasks.items() if t["kind"]=="replay"}
    m=dict(spec=SPEC,tasks=tasks,source=arg.source,workers=arg.workers,config=CFG,physical=deps["sha256"],
           teacher=teacher_model()["sha256"],versions=runtime_versions(),baselines=digests,
           scripts={f.name:sha(f.read_bytes()) for f in Path(__file__).parent.glob('*.py')})
    m["id"]=sha(dump(m))
    return m,folder


def initialize(output,folder,eid):
    global DEST,FOLDER,MODELS_ACTIVE,EID
    check(content_hash(config.load())==CONFIG,"configuration drift")
    DEST,FOLDER,EID=output,folder,eid
    MODELS_ACTIVE={8:model(folder,8),9:model(folder,9)}
    runtime()


def evaluate(key,t,baseline):
    start=time.perf_counter()
    case=t["case"]
    v=t["version"]
    policy=MODELS[v][0]
    check(content_hash(case)==t["case_sha"] and t["field"]==field_hash(case["scenario"],CFG),"scene changed")
    ref=None
    if baseline:
        src=FOLDER/f"round_{v:02d}"/"records"/(case["case_id"]+".json.gz")
        obj=load(src,baseline)
        ref=obj["data"]
        check(obj["sha256"]==sha(dump(ref)) and ref["batch"]==MODELS[v][3] and
              ref["case_sha256"]==t["case_sha"],"wrong historical record")
        actors.validate_record(ref,case,LABEL,policy,True)
        b=src.read_bytes()
        check(sha(b)==baseline,"historical record changed")
        with (DEST/"reference"/(key+".json.gz")).open("xb") as f:
            f.write(b)
    d=actors.fly(case,LABEL,MODELS_ACTIVE[v],True)
    row=actors.validate_record(d,case,LABEL,policy,True)
    differences=None
    if ref is not None:
        differences=compare_baseline(d,ref,0)
        if d["steps"]!=ref["steps"]:
            differences.append("steps")
    receipt=dict(key=key,experiment=EID,case_sha=t["case_sha"],field=t["field"],factor=t["factor"],
                 version=v,kind=t["kind"],hit=row["hit"],outcome=row["failure_category"],G=row["G"],
                 baseline=baseline,differences=differences,seconds=time.perf_counter()-start)
    h=save(DEST/"records"/(key+".json.gz"),dict(receipt=receipt,data=d))
    return dict(receipt,sha256=h)


def run(arg):
    start=time.perf_counter()
    check(1<=arg.workers<=min(44,len(os.sched_getaffinity(0))),"worker count")
    m,folder=prepare(arg)
    out=arg.out
    out.mkdir(exist_ok=False)
    (out/"records").mkdir()
    (out/"reference").mkdir()
    save(out/"manifest.json",m)
    print("READY",m["id"],len(m["tasks"]),flush=True)
    pool=ProcessPoolExecutor(arg.workers,mp_context=mp.get_context("spawn"),initializer=initialize,
                             initargs=(out,folder,m["id"]))
    rows=[]
    try:
        jobs={pool.submit(evaluate,k,t,m["baselines"].get(k)):k for k,t in m["tasks"].items()}
        for f in as_completed(jobs):
            r=f.result()
            check(jobs[f]==r["key"],"job mismatch")
            rows.append(r)
            print("RETURN",len(rows),r["key"],r["factor"],r["outcome"],r["differences"],round(r["seconds"],1),flush=True)
        verify(rows,m["tasks"])
        elapsed=time.perf_counter()-start
        h=save(out/"index.json",dict(id=m["id"],rows=rows,elapsed_s=elapsed))
        print("COMPLETE",h,elapsed,flush=True)
    except BaseException:
        save(out/"error.json",dict(rows=rows,traceback=traceback.format_exc()))
        for child in list((pool._processes or {}).values()):
            if child.is_alive():child.terminate()
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("history","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--workers",required=True,type=int)
    p.add_argument("--source",required=True)
    run(p.parse_args())
