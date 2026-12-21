"""One pool, dependent branches released as soon as a shared prefix is sealed."""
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


from concurrent.futures import wait,FIRST_COMPLETED
import fork_control as fc
DESIGN="c70fc22e3e003fdb83eeec47b14fd09e5fb5d4574fa20d49e5380840c1b9c772"


def check_spec(spec):
    require(digest(spec)==DESIGN and spec["policy"]==ACTORS["v12"] and spec["solver"]==SOLVER
        and spec["arms"]==fc.ARMS and spec["times"]==fc.TIMES and not spec["official_test"]
        and not spec["training"] and spec["seconds"]==8,"wrong design")
    cs=spec["cases"]
    require(len(cs)==len({c["case_id"] for c in cs})==8 and
            {(c["scenario"]["seed"],c["slot"]) for c in cs}==
            {(i,j) for i in range(43960000,43960004) for j in (0,1)},"unpaired schedule")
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
                launch=sha((home/"launch.sha256").read_bytes()),rules=[v1.SETTINGS,v2.RULE,v3.RULE,fc.RULE])



def init(home,out,ident,verify):
    global OUTPUT,ID,POLICY,CHECK
    OUTPUT,ID,CHECK=out,ident,verify
    POLICY=policies(home/"return_cross")["v12"]
    contract.runtime()


def prefix_key(c):
    return dict(case=digest(c),policy=ACTORS["v12"],role="prefix")


def branch_key(c,t,a,sig):
    return dict(case=digest(c),policy=ACTORS["v12"],prefix=sig,t=t,arm=a)


def one(job):
    c,t,a,expected=job
    folder=OUTPUT/"flights"/c["case_id"]
    path=folder/"prefix.json.gz"
    key=prefix_key(c)
    cached=path.exists()
    if not cached:
        require(not CHECK and t is None,"missing prefix")
        store(path,ID,key,fc.prefix(c,POLICY))
    parent,sig=load(path,ID,key)
    if t is None:
        fc.check_prefix(parent,c,POLICY)
        return dict(receipt=sig,case_id=c["case_id"],snapshots=list(parent["snapshots"]),
                    wall_s=parent["prefix_wall"]),cached,os.getpid()
    require(expected==sig,"prefix changed")
    k=branch_key(c,t,a,sig)
    path=folder/(str(t)+"_"+a+".json.gz")
    cached=path.exists()
    if not cached:
        require(not CHECK,"missing suffix")
        store(path,ID,k,fc.suffix(c,POLICY,parent,t,a))
    x,sig=load(path,ID,k)
    fc.validate(x,c,POLICY,parent,t,a)
    return fc.result(c,t,a,x,parent,sig),cached,os.getpid()


def schedule(c,sig):
    return [(c,t,a,sig) for a in ("base","coast48","joint48","up12","up48","down48") for t in fc.TIMES]


def validate_rows(spec,rows,parents):
    ids={c["case_id"] for c in spec["cases"]}
    require(len(parents)==8 and {p["case_id"] for p in parents}==ids,"missing prefixes")
    require({(r["case_id"],r["t"],r["arm"]) for r in rows}==
            {(k,t,a) for k in ids for t in fc.TIMES for a in fc.ARMS} and
            len(rows)==len({v["receipt"] for v in rows})==96,"unpaired results")
    for cid in ids:
        for t in fc.TIMES:
            g=[r for r in rows if r["case_id"]==cid and r["t"]==t]
            require(len({(r["anchor"],r["reached"],r["interrupted"]) for r in g})==1,
                "branch state mismatch")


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
    rows,parents=[],[]
    start=time.time()
    cases=spec["protocol"]["cases"]
    with (out/(mode+".jsonl")).open("ab",buffering=0) as log, ProcessPoolExecutor(
            workers,mp_context=get_context("spawn"),initializer=init,initargs=(home,out,ident,verify)) as pool:
        jobs=[(c,None,"prefix",None) for c in cases]
        active={pool.submit(one,job):job for job in jobs}
        while active:
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for f in done:
                c,t,a,_=active.pop(f)
                event=dict(case_id=c["case_id"],t=t,arm=a,timestamp=time.time(),verify=verify)
                try:
                    require(not (out/"STOP").exists() and not (home/"STOP").exists(),"stop requested")
                    r,cached,pid=f.result()
                except BaseException:
                    log.write(encode(dict(event,error=traceback.format_exc()))+b"\n")
                    for pend in active:
                        pend.cancel()
                    for proc in list((getattr(pool,"_processes",None) or {}).values()):
                        if proc.is_alive():
                            proc.terminate()
                    raise
                log.write(encode(dict(event,cached=cached,pid=pid,row=r))+b"\n")
                if t is None:
                    parents.append(r)
                    print("prefix",len(parents),c["case_id"],r["snapshots"],flush=True)
                    for job in schedule(c,r["receipt"]):
                        active[pool.submit(one,job)]=job
                else:
                    rows.append(r)
                    print(len(rows),c["case_id"],t,a,r["failure_category"],r["continuation_wall_s"],flush=True)
    validate_rows(spec["protocol"],rows,parents)
    require(digest(identity(home))==ident,"configuration changed")
    data=dict(parents=sorted(parents,key=lambda r:r["case_id"]),
              rows=sorted(rows,key=lambda r:(r["case_id"],r["t"],r["arm"])))
    if verify:
        saved,sig=load(ledger,ident,"ledger")
        require(encode(saved)==encode(data),"second read differs")
    else:
        sig=store(ledger,ident,"ledger",data)
    print("FINISHED",mode,len(rows),sig,time.time()-start,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["check","fly","verify"])
    ap.add_argument("--home",type=Path,required=True)
    ap.add_argument("--workers",type=int,required=True)
    args=ap.parse_args()
    batch(args.mode,args.home.resolve(),args.workers)
