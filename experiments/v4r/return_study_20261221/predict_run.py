"""Separate Linux batch for 60 paired tasks. All three arms fly locally on the same allocation."""
import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from pathlib import Path

import run
import energy_control as v1
import reserve_control as v2
import predict_control as v3
from app import contract
from energy_run import row
from return_study.identity import ACTORS, SOLVER, policies
from return_study.records import sha,encode,unpack,load,put,store,digest,require
from target_rl.plan_identity import source_identity,dependency_manifest,runtime_versions,content_hash

DESIGN="77ec8f966c38eb3cff2f4385034c14a2ba5de8538ba3262a0b9a1d5aac8a4bfd"
ARMS=("base","bounded","predict")


def check_spec(spec):
    require(digest(spec)==DESIGN and spec["policy"]==ACTORS["v12"] and
            spec["solver"]==SOLVER and len(spec["tasks"])==60 and spec["arms"]==list(ARMS)
            and spec["seconds"]==8 and not spec["official_test"] and not spec["training"],"protocol drift")
    tasks=[z["case"] for z in spec["tasks"]]
    require(len({c["case_id"] for c in tasks})==60 and
            len({(c["scenario_id"],c["target_id"]) for c in tasks})==60,"duplicate task")
    return spec


def identity(home):
    spec=check_spec(unpack((home/"design.json").read_bytes()))
    policy=policies(home/"return_cross")["v12"]
    cfg=contract.CFG
    dep=dependency_manifest(cfg,run.ROOT,active_only=True)
    src=source_identity(run.ROOT)
    require(src["commit"]==SOLVER and src["source_clean"] and
            dep["sha256"]==contract.RULES["physical"] and dep["candidate_count"]==2091 and
            dep["candidate_mode"]=="all" and not dep["runtime"]["safety_options"]["lookahead_enabled"]
            and cfg["chain"]["true_ocp_fallback"] and cfg["mission"]["duration_s"]==1200 and
            cfg["hit"]=={"range_km":5.,"speed_mps":25.} and content_hash(cfg)==contract.RULES["config"]
            and os.environ.get("CERTIFIED_FLIGHT_REQUIRE_COMPILED")=="1","physical contract")
    rt=runtime_versions()
    rt.pop("platform",None)  # kernel release differs on login and compute hosts
    return dict(protocol=spec,policy=policy["sha256"],config=cfg,source=src,dependencies=dep,
                code=(home/"DRIVER_COMMIT").read_text().strip(),runtime=rt,python=sha(Path(sys.executable).read_bytes()),
                launch=sha((home/"launch.sha256").read_bytes()),rules=[v1.SETTINGS,v2.RULE,v3.RULE])


def schedule(spec):
    work=[(z["case"],z["panel"],a) for z in spec["tasks"] for a in ARMS]
    def order(job):
        c,g,a=job
        # Dispatch all arms of low-speed fields before the short jobs. Never wait for a panel.
        group=0 if g=="edge" else 1 if g=="blind" and c["slot"]==0 else 2 if g=="low" else 3
        return (group,c["slot"],c["scenario_id"],a)
    return sorted(work,key=order)


def init(home,out,ident,verify):
    global OUTPUT,ID,POLICY,CHECK
    OUTPUT,ID,CHECK=out,ident,verify
    POLICY=policies(home/"return_cross")["v12"]
    contract.runtime()


def detail(x):
    qs=[r for r in x["requests"] if r.get("prediction") is not None]
    changed=[r for r in qs if r["action"]!=r["v2_action"]]
    trials=[z for r in qs for z in r["prediction"]["trials"]]
    return dict(forecast_epochs=len(qs),nominal_predictions=len(trials),
        completed_nominal=sum(z["valid"] for z in trials),
        no_complete_forecast=sum(not any(p["valid"] for p in z["prediction"]["trials"]) for z in qs),
        short_predictions=sum(len(q["prediction"]["short"] or []) for q in qs),
        changed_vs_v2_request=len(changed),first_change_vs_v2=changed[0]["t"] if changed else None,
        changed_at_zero=sum(q["v2_action"]%6==0 and q["action"]%6==0 for q in changed),
        altered_preference=sum(q["prediction"]["trials"][q["prediction"]["choice"]]["preferred"]!=
                               q["prediction"]["trials"][0]["preferred"] for q in changed),
        forecast_s=sum(q["prediction"]["wall_s"] for q in qs))


def key(c,g,a):
    return dict(case=digest(c),policy=ACTORS["v12"],arm=a,panel=g)


def extract(c,g,a,x,sig):
    result=row(c,g,a,x,sig,"same_cloud_batch")
    r=x["row"]
    require(r["case_id"]==c["case_id"] and r["scenario_id"]==c["scenario_id"] and
            r["controller"]["policy_sha256"]==ACTORS["v12"] and
            r["failure_category"] in ("COMPLETED_HIT","COMPLETED_MISS","CERTIFICATION_REJECTED",
                    "EXECUTION_REJECTED","PHYSICAL_CONSTRAINT_VIOLATION","AERODYNAMIC_MODEL_DOMAIN_EXIT")
            and r["hit"]==(r["failure_category"]=="COMPLETED_HIT"),"identity or outcome mismatch")
    if r["failure_category"].startswith("COMPLETED"):
        require(r["t_end"]==1200 and r["hit"]==(abs(r["dD_km"])<=5 and abs(r["dV_mps"])<=25),
                "terminal mismatch")
    result.update(detail(x))
    return result


def one(job):
    c,g,a=job
    file=OUTPUT/"flights"/c["case_id"]/(a+".json.gz")
    cached=file.exists()
    k=key(c,g,a)
    if not cached:
        require(not CHECK,"missing flight")
        x=(v1.simulate(c,POLICY,"base") if a=="base" else
           v2.simulate(c,POLICY) if a=="bounded" else v3.simulate(c,POLICY))
        store(file,ID,k,x)
    x,sig=load(file,ID,k)
    if a=="base":
        v1.validate(x,c,POLICY,a)
    elif a=="bounded":
        v2.validate(x,c,POLICY)
    else:
        v3.validate(x,c,POLICY)
    return extract(c,g,a,x,sig),cached,os.getpid()


def batch(mode,home,workers):
    require(__debug__ and workers==48 and home.resolve()==run.HERE.parent.resolve(),"deployment")
    out=home.with_name(home.name+"_results")
    prep=home.with_name(home.name+"_preflight")/"identity.json"
    spec=identity(home)
    ident=digest(spec)
    print(mode,ident,runtime_versions()["platform"],flush=True)
    if mode=="check":
        require(not out.exists(),"old run")
        put(prep,encode(spec))
        require(prep.read_bytes()==encode(spec),"preflight persistence")
        return
    require(mode in ("fly","verify") and prep.read_bytes()==encode(spec),"preflight identity drift")
    verify=mode=="verify"
    marker=out/"identity.json"
    require(marker.exists() or (not verify and not out.exists()),"unbound output")
    put(marker,encode(spec))
    ledger=out/"ledger.json.gz"
    if verify:
        require(ledger.is_file(),"no ledger to verify")
    work=schedule(spec["protocol"])
    rows=[]
    start=time.time()
    with (out/(mode+".jsonl")).open("ab",buffering=0) as log, ProcessPoolExecutor(
            workers,mp_context=get_context("spawn"),initializer=init,initargs=(home,out,ident,verify)) as pool:
        active={pool.submit(one,job):job for job in work}
        for f in as_completed(active):
            c,g,a=active[f]
            event=dict(case_id=c["case_id"],panel=g,arm=a,timestamp=time.time(),verify=verify)
            try:
                require(not (out/"STOP").exists() and not (home/"STOP").exists(),"stop requested")
                r,cached,pid=f.result()
            except BaseException:
                log.write(encode(dict(event,error=traceback.format_exc()))+b"\n")
                for pend in active:
                    pend.cancel()
                # An engineering exception stops this allocation, never mark the case as a miss.
                for proc in list((getattr(pool,"_processes",None) or {}).values()):
                    if proc.is_alive():
                        proc.terminate()
                raise
            rows.append(r)
            log.write(encode(dict(event,cached=cached,pid=pid,row=r))+b"\n")
            print(len(rows),g,c["case_id"],a,r["failure_category"],round(r["wall_s"],1),flush=True)
    rows.sort(key=lambda r:(r["panel"],r["case_id"],r["arm"]))
    require(len(rows)==len({v["receipt"] for v in rows})==len(work)==180 and
            digest(identity(home))==ident,"incomplete or changed experiment")
    if verify:
        saved,sig=load(ledger,ident,"ledger")
        require(encode(saved)==encode(rows),"second read differs")
    else:
        sig=store(ledger,ident,"ledger",rows)
    print("FINISHED",mode,len(rows),sig,time.time()-start,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["check","fly","verify"])
    ap.add_argument("--home",type=Path,required=True)
    ap.add_argument("--workers",type=int,required=True)
    args=ap.parse_args()
    batch(args.mode,args.home.resolve(),args.workers)
