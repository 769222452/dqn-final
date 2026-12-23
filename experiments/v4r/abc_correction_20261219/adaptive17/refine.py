"""Continue from an immutable Center17 DAgger checkpoint, never from a historical student."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import sys
import time
import traceback

from . import contract as t, flights, run, refine_design as rd, refine_store as store
from . import refine_actor as actor, refine_timing as timing, refine_report
from .contract import ROOT, WORKERS, c, ca, check, digest, file_sha256, np, search

def ars(ledger,student,points):
    """Four paired ARS updates, only the last iterate proceeds, even if an earlier one scores better."""
    theta=[0.]*6
    rng=np.random.default_rng(rd.ARS["algorithm_seed"])
    for i in range(rd.ARS["rounds"]):
        name=f"ars{i+1:02d}"
        group=points[i*rd.BATCH:(i+1)*rd.BATCH]
        batch=dict(number=i+1,z=rng.normal(size=(rd.ARS["directions"],6)).tolist())
        probes=search.roles(batch,theta)
        probes["current"]=theta
        roles={m:(rd.offset(student,u,ledger.key),rd.BASE) for m,u in probes.items()}
        raw=ledger.batch(name,group,roles)
        scores={m:t.metrics(rows) for m,rows in raw.items()}
        for v in scores.values():
            v["weighted_G"]=v["mean_G"]
        proposal=search.update(batch,theta,scores)
        policy=rd.offset(student,proposal["theta"],ledger.key)
        updated=ledger.batch(name+"_updated",group,dict(updated=(policy,rd.BASE)))
        ledger.publish(ROOT/"ars"/(name+".json"),dict(batch=batch,theta=theta,probes=probes,
                       scores=scores,proposal=proposal,model=policy["sha256"],
                       updated=t.metrics(updated["updated"])))
        theta=proposal["theta"]
    ledger.publish(ROOT/"ars/frozen.json",dict(experiment=ledger.key,student=student["sha256"],
                   theta=theta,policy=policy))
    return policy


def summary(r):
    return dict(seed=r["seed"],case_id=r["case_id"],G=r["G"],hit=r["hit"],failed=r["failed"],
                target_range_km=r["target_range_km"],target_speed_mps=r["target_speed_mps"],
                physical=r["physical_violation"],dd=r["dD_km"],dv=r["dV_mps"])


def fit_windows(ledger,p,points):
    check([x["case"]["scenario"]["seed"] for x in points]==list(timing.FIT),"wrong timing panel")
    base=ledger.batch("baseline",points,dict(base=(p,rd.BASE)))
    runs=ledger.batch("windows",points,{m:(p,rd.forced(m)) for m in timing.ACTIONS})
    traces={}
    for k in timing.FIT:
        ref=ledger.flight("baseline","base",k)
        traces[k]=ref["trace"]
        for m,(start,_) in timing.ACTIONS.items():
            actor.check_prefix(ledger.flight("windows",m,k),ref,start)
    data={m:{r["seed"]:summary(r) for r in rows} for m,rows in {**base,**runs}.items()}
    rule,selection=timing.fit(data,traces)
    ledger.publish(ROOT/"timing/selection.json",selection)
    frozen=store.bundle(p,rule,ledger.key)
    path=ROOT/"timing/frozen.json"
    ledger.publish(path,frozen)
    return store.restore(path,ledger.key,frozen["sha256"]),selection


def replay(ledger,policy,selection,points):
    """The online clock must implement the schedule the fit trace predicted, including no intervention."""
    out=ledger.batch("replay",points,{"adaptive":policy})["adaptive"]
    roles={tuple(v):m for m,v in timing.ACTIONS.items()}
    index={p["case"]["scenario"]["seed"]:p for p in points}
    schedule={}
    for r,predicted in zip(out,selection["train"]["picked"],strict=True):
        k=r["seed"]
        m="base" if r["start_s"] is None else roles[(r["start_s"],r["duration_s"])]
        check(m==predicted,"learned clock differs from untreated prefix")
        tag="baseline" if m=="base" else "windows"
        actor.replay(ledger.flight("replay","adaptive",k),ledger.flight(tag,m,k))
        schedule[k]=m
    keys=sorted(index,key=lambda k:(schedule[k]=="base",k))[:3]
    stored=c.read(ROOT/"timing/frozen.json")
    reloaded=store.restore(ROOT/"timing/frozen.json",ledger.key,store.bundle(*policy,ledger.key)["sha256"])
    ledger.batch("reload",[index[k] for k in keys],{"reload":reloaded})
    for k in keys:
        actor.replay(ledger.flight("reload","reload",k),ledger.flight("replay","adaptive",k))
    ledger.publish(ROOT/"timing/replayed.json",dict(model=stored["sha256"],schedule=schedule,reload=keys))


def execute(ledger,student,points):
    optimized=ars(ledger,student,points["search"])
    policy,selection=fit_windows(ledger,optimized,points["timing"])
    replay(ledger,policy,selection,points["timing"])
    roles=rd.roles(student,optimized,policy[1],selection["constant"])
    check(tuple(roles)==rd.METHODS,"missing comparison")
    admit=ledger.batch("admit",points["admit"],roles)
    decision=rd.decide(points["admit"],admit)
    ledger.publish(ROOT/"decision.json",decision)
    checkpoint=store.bundle(*roles[decision["selected"]],ledger.key)
    ledger.publish(ROOT/"selected.json",checkpoint)
    store.restore(ROOT/"selected.json",ledger.key,checkpoint["sha256"])
    print("SELECTED",decision["selected"],decision["reasons"],flush=True)
    evaluation=ledger.batch("evaluation",points["evaluation"],roles)
    check(ledger.total==rd.LIMIT,"flight budget mismatch")
    panels=dict(admit=admit,evaluation=evaluation)
    reports=refine_report.render(panels,selection,decision)
    for name,b in reports.items():
        path=ROOT/"report"/name
        if ledger.readonly:
            check(path.read_bytes()==b,"report mismatch "+name)
        else:
            c.atom(path,b)
    log=dict(experiment=ledger.key,flights=ledger.total,selection=decision["selected"],
             selected_sha256=checkpoint["sha256"],adaptive_sha256=store.bundle(*policy,ledger.key)["sha256"],
             reports={n:c.sha(b) for n,b in reports.items()},
             scores={k:{m:t.metrics(r) for m,r in panel.items()} for k,panel in panels.items()})
    ledger.publish(ROOT/"summary.json",log)
    return log


def prepare(source,expected,training_sha=None):
    check(source.is_dir() and ROOT!=source and ROOT not in source.parents and source not in ROOT.parents,
          "refinement needs a separate output root")
    if training_sha is None:
        student,parent=rd.verified_student(source,expected)
        ancestry=dict(source_complete=file_sha256(source/"complete.json"))
    else:
        from .training_checkpoint import training_record
        record=training_record(source,expected,training_sha)
        student,parent=rd._verified_student(source,expected,record)
        ancestry=dict(source_training=record)
    points=rd.cohorts()
    # Use the same physics identity checks as the training command. Child code has its own commit.
    current=t.identity(digest(points["evaluation"]))
    for k in ("physics","config","teacher","actor_source"):
        check(current["runtime"][k]==parent["runtime"][k],"changed flight dependency "+k)
    check(list(timing.FIT)==[x["case"]["scenario"]["seed"] for x in points["timing"]],"timing identities")
    info=ca.json_value(dict(design=rd.DESIGN,timing=timing.SPEC,environment=current,
                            source_experiment=expected,source_revision=parent["revision"],
                            **ancestry,student=student["sha256"],
                            input_round=student["fit_identity"]["generation"],
                            panels={k:digest(v) for k,v in points.items()}))
    return student,points,dict(info,id=digest(info))


def main(mode,source,expected,training_sha=None):
    check(mode in ("check","run","verify"),"unknown mode")
    verify=mode=="verify"
    check(verify or not (ROOT/"complete.json").exists(),"sealed refinement, use verify")
    if verify:
        receipt=c.read(ROOT/"complete.json")
        check(run.hashes(ROOT)==receipt["files"],"modified results")
    student,points,info=prepare(source,expected,training_sha)
    key=info["id"]
    stage=store.Ledger(key,None,verify)
    for name,data in [("identity",info),("panels",points),("student",student)]:
        path=ROOT/(name+".json")
        check(mode=="check" or path.exists(),"must seal before training")
        stage.publish(path,data)
    print("REFINE_READY",key,info["input_round"],student["sha256"],rd.LIMIT,flush=True)
    if mode=="check":
        return
    if not verify:
        check(not (ROOT/"complete.json").exists() and not (ROOT/"STOP").exists(),"already done or stopped")
        check(os.environ["SLURM_CPUS_PER_TASK"]==str(WORKERS) and len(os.sched_getaffinity(0))>=WORKERS,
              "wrong allocation")
        job=os.environ["SLURM_JOB_ID"]
        t.save(ROOT/"jobs"/(job+".json"),dict(job=job,experiment=key,affinity=sorted(os.sched_getaffinity(0))))
    else:
        check(receipt["experiment"]==key and receipt["flights"]==rd.LIMIT,"wrong completed job")
    # Verify can be run on a small standalone machine. It never dispatches a new flight.
    n=min(WORKERS,len(os.sched_getaffinity(0))) if verify else WORKERS
    with ProcessPoolExecutor(max_workers=n,mp_context=get_context("spawn"),initializer=flights.init) as pool:
        stage.pool=pool
        log=execute(stage,student,points)
    if verify:
        check(run.hashes(ROOT)==receipt["files"],"archive changed during verification")
    else:
        t.save(ROOT/"complete.json",dict(experiment=key,flights=stage.total,job=job,files=run.hashes(ROOT)))
    print("REFINE_VERIFIED" if verify else "REFINE_COMPLETE",key,stage.total,log["selection"],flush=True)


if __name__=="__main__":
    import fcntl
    check(len(sys.argv) in (4,5),"expected mode, source, ID and optional frozen SHA-256")
    mode,path,expected=sys.argv[1:4]
    source=Path(path).resolve()
    check(ROOT!=source and ROOT not in source.parents and source not in ROOT.parents,"overlapping runs")
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main(mode,source,expected,*sys.argv[4:])
        except BaseException:
            if mode!="verify" and not (ROOT/"complete.json").exists():
                c.atom(ROOT/"errors"/("stop_"+str(time.time_ns())+".log"),traceback.format_exc().encode())
            raise
