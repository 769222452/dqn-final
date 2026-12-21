"""V3 checkpoints and controlled request interventions. No truth values enter a decision."""
from copy import deepcopy
import time
import run
import predict_control as v3
from predict_control import v2,e
from return_study.records import require,digest
from return_study.trajectory import capture,restart
from return_study.observables import observe
from energy_run import row as flight_row

TIMES=[600,792]
# Direction relative to the current V3 request, number of 12 s decisions, request minimum drag.
ARMS={"base":[0,0,False],"up12":[1,1,False],"up48":[1,4,False],
      "down48":[-1,4,False],"coast48":[0,4,True],"joint48":[1,4,True]}
RULE=dict(parent=v3.RULE,times=TIMES,arms=ARMS,choice="nearest new preferred CL or accumulate to grid endpoint")


def proposal(a,indices,direction,coast):
    """Prefer a change in the real probe order. No certificate is assumed."""
    require(type(a) is int and 0<=a<30 and direction in (-1,0,1) and len(indices)==5,"action space")
    i,w=divmod(a,6)
    j=i
    if direction:
        for k in range(i+direction,5 if direction>0 else -1,direction):
            j=k
            if indices[i]!=indices[j]:
                break
    return j*6+(0 if coast else w)


def instrument(env,actor,arm):
    original=actor.decision_log[-1]
    a=int(original["action"])
    view=observe(env,a,retained=actor.u)
    ds=[x for _,x in sorted(zip(view["levels"],view["diagnostics"],strict=True))]
    indices=[d["first_index"] for d in ds]
    direction,_,coast=ARMS[arm]
    b=proposal(a,indices,direction,coast)
    original.update(fork=dict(reference=a,reference_delta=original["delta_cl"],reference_w=original["requested_w"],
                         proposal=b,order=indices,grid=ds,cl_before=float(env.cl_t)),
                    action=b,delta_cl=env.w["cl_levels"][b//6],requested_w=env.w["w_levels"][b%6])
    return b


def package(env,actor,c,p,plans,sink,screen,arm,wall):
    sim=e.runtime()
    env._evidence=None
    data=dict(steps=env.log,execution=env.execution_log,transactions=sink.events,
        requests=actor.decision_log,start_index=int(sim.start),certified_cl_values=list(sim.cl_actions),
        plans=plans,labels=[],screen=screen)
    if env.done:
        r=e.flight_result(env,wall)
        r.update(case_id=c["case_id"],method=e.NET,stratum=c["case_id"][-1],scenario_id=c["scenario_id"],
            controller=dict(kind=e.NET,cycles=actor.cycles,geometry=None,morph=True,certifier_q_margin=e.Q,
                    policy_sha256=p["sha256"],inference_wall_s=actor.inference_wall_s,continuation=arm,
                    rule=digest(RULE)))
        data["row"]=r
    return e.json_value(data)


def prefix(c,p):
    start=time.perf_counter()
    e.runtime()
    env=e.actors.Flight(c,True)
    actor=e.actors.Student(env,p)
    plans,trace,snaps=[],[],{}
    env._evidence=sink=v2.Recorder([])
    with v2.install(e.core(False)["certifier"],trace):
        while not env.done:
            a=v3.choose(env,actor)
            if env.t%48==0:
                plans.append([env.t,actor.u.tolist()])
            if env.t in TIMES:
                now=int(env.t)
                snaps[str(now)]=capture(env,actor)
                snaps[str(now)]["inference"]=actor.inference_wall_s
                if now==max(TIMES):
                    break
            env.step(a)
    elapsed=time.perf_counter()-start
    result=package(env,actor,c,p,plans,sink,trace,"prefix",elapsed)
    result.update(snapshots=e.json_value(snaps),prefix_wall=elapsed)
    return result


def check_prefix(parent,c,p):
    keys=parent["snapshots"]
    stopped="row" in parent
    if stopped:
        e.actors.validate_record(parent,c,e.NET,p["sha256"],True)
    require(stopped or len(parent["steps"])==max(TIMES)//3,"prefix incomplete")
    end=len(parent["steps"])*3
    expected=[str(t) for t in TIMES if t<end or (t==end and not stopped)]
    require(list(keys)==expected and len(parent["transactions"])==len(parent["execution"])==len(parent["steps"]),
            "incomplete snapshots")
    for t in expected:
        ck=keys[t]
        a=ck["state"]
        req=parent["requests"][int(t)//12]
        require(a["attributes"]["t"]==int(t)==req["t"] and a["target"]==c["target"] and
                a["scenario"]==c["scenario"] and a["chain_state"]["transition"]["duration"]==8 and
                req["prediction"] is not None and req["action"]==ck["base"] and ck["retained"]==req["retained"]
                and ck["cycles"]==int(t)//48+1,"invalid checkpoint")


def suffix(c,p,parent,t,arm):
    require(t in TIMES and arm in ARMS,"invalid branch")
    if str(t) not in parent["snapshots"]:
        require("row" in parent,"missing prefix")
        return {"reached":False,"parent_failure":parent["row"]["failure_category"]}
    start=time.perf_counter()
    sim=e.runtime()
    env,actor=restart(parent,t,p)
    ck=parent["snapshots"][str(t)]
    actor.inference_wall_s=ck["inference"]
    plans=deepcopy(parent["plans"][:actor.cycles])
    trace=deepcopy([z for z in parent["screen"] if z["t"]<t])
    env._evidence=sink=v2.Recorder(deepcopy(parent["transactions"][:t//3]))
    with v2.install(e.core(False)["certifier"],trace):
        while not env.done:
            if env.t==t:
                a=ck["base"] # already planned, predicted and captured before step
            else:
                a=v3.choose(env,actor)
                if env.t%48==0:
                    plans.append([env.t,actor.u.tolist()])
            if env.t<t+12*ARMS[arm][1]:
                a=instrument(env,actor,arm)
            env.step(a)
    result=package(env,actor,c,p,plans,sink,trace,arm,time.perf_counter()-start)
    result.update(reached=True,anchor=digest(ck))
    return result


def validate(x,c,p,parent,t,arm):
    reached=str(t) in parent["snapshots"]
    require(x["reached"] is reached,"reach status")
    if not reached:
        require(x==dict(reached=False,parent_failure=parent["row"]["failure_category"]),"fabricated data")
        return
    ck=parent["snapshots"][str(t)]
    require(x["anchor"]==digest(ck),"checkpoint changed")
    r=x["row"]
    e.actors.validate_record(x,c,e.NET,p["sha256"],True)
    require(r["controller"]["rule"]==digest(RULE) and r["controller"]["continuation"]==arm and
            r["failure_category"] in {"COMPLETED_HIT","COMPLETED_MISS","PHYSICAL_CONSTRAINT_VIOLATION",
                "CERTIFICATION_REJECTED","EXECUTION_REJECTED","AERODYNAMIC_MODEL_DOMAIN_EXIT"},"invalid branch")
    for k,n in (("requests",12),("steps",3),("execution",3),("transactions",3)):
        require(x[k][:t//n]==parent[k][:t//n],"prefix differs "+k)
    require(x["plans"][:ck["cycles"]]==parent["plans"][:ck["cycles"]],"actor memory")
    direction,count,coast=ARMS[arm]
    for q in x["requests"]:
        now=int(q["t"])
        change=t<=now<t+count*12
        require(change==("fork" in q),"window drift")
        raw=dict(q)
        if change:
            d=raw.pop("fork")
            a,b=d["reference"],q["action"]
            raw.update(action=a,requested_w=d["reference_w"],delta_cl=d["reference_delta"])
            k=now//3
            require(d["order"]==[s["first_index"] for s in d["grid"]] and
                    b==d["proposal"]==proposal(a,d["order"],direction,coast) and
                    raw["requested_w"]==e.CFG["actions"]["morph_levels"][a%6] and
                    raw["delta_cl"]==e.CFG["actions"]["cl_levels"][a//6],"wrong intervention")
            obs=x["transactions"][k]["checked"]
            if obs and obs[0]:
                require(obs[0][0]==d["order"][b//6],"actual first certification probe differs")
            require(abs(d["grid"][b//6]["cl_target"]-x["execution"][k]["cl_target"])<1e-12,"CL target")
        if now==t:
            require(raw==parent["requests"][t//12],"first proposal recomputed")
        if raw["prediction"] is not None:
            pr=raw["prediction"]
            require(pr["trials"][pr["choice"]]["a"]==raw["action"],"prediction trace")
        else:
            require(raw["action"]==raw["v2_action"],"unregistered change")
    denied=[]
    for tx,ex in zip(x["transactions"],x["execution"],strict=True):
        require(tx["t"]==ex["t"] and tx["CL_raw"]==ex["certified_cl"] and
                tx["channel"]==ex["channel"] and ex["committed"]==(tx["mach"] is not None),"execution mismatch")
        for ids,rs in zip(tx["checked"],tx["reasons"],strict=True):
            denied.extend((tx["t"],i,reason) for i,reason in zip(ids,rs,strict=True)
                          if reason in (e.FILTER,v2.HEIGHT_FILTER))
        if ex["committed"]:
            h=tx["altitude"]
            require(h["nominal"]>=min(h["start"],20000+v2.RULE["altitude_buffer_m"])-1.01e-6 and
                    tx["mach"]["nominal"]>=min(h["M"]-3.5,v2.RULE["mach_buffer"])-1.01e-10,"guard drift")
    require(denied==[(z["t"],z["index"],z["reason"]) for z in x["screen"]],"screen proof mismatch")
    require(sum(z["oracle_events"] for z in x["transactions"])==r["evidence_stats"]["oracle_attempts"],
            "oracle count drift")


def result(c,t,arm,x,parent,sig):
    reached=x["reached"]
    d=x if reached else parent
    r=flight_row(c,"fork",arm,d,sig,"new_suffix" if reached else "unreached")
    baseline=d["requests"][t//12] if reached else None
    trials=baseline["prediction"]["trials"] if reached else []
    stats=parent["snapshots"][str(t)]["state"]["evidence_stats"] if reached else None
    r.update(t=t,reached=reached,interrupted=not any(z["valid"] for z in trials) if reached else None,
        reference_reason=trials[0]["reason"] if trials else None,
        reference_t_end=trials[0]["t_end"] if trials else None,
        continuation_oracle_attempts=r["oracle_attempts"]-stats["oracle_attempts"] if reached else None,
        continuation_oracle_accepted=r["oracle_accepted"]-stats["oracle_accepted"] if reached else None,
        continuation_wall_s=r["wall_s"] if reached else None,
        edits=sum(q["fork"]["reference"]!=q["action"] for q in d["requests"] if "fork" in q),
        anchor=x.get("anchor"))
    return r
