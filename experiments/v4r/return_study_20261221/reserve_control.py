"""A second, narrower engineering candidate. No changes to the certified solver."""
import math
import time
from dataclasses import replace
from contextlib import contextmanager

import energy_control as e
from return_study.records import digest,require
from target_rl.plan_evidence import json_value,flight_result

RULE=dict(seconds=8.,early_end=400,early_coast=.78,terminal_rate=.53,ref_min=1058.,
          max_trim=2,pressure_step=.025,minimum_time=168.,mach_buffer=e.BUFFER,
          altitude_buffer_m=12.)
HEIGHT_FILTER="HEIGHT_RESERVE_NOT_MET"


def limit(t,distance_m,target,capacity,ratio,level,cap):
    """Two intervening regimes. No case identifiers or truth-model parameters."""
    T=1200-t
    require(0<=t<1200 and 0<=level<=5 and all(math.isfinite(q) for q in
            (t,distance_m,target,capacity,ratio,cap)),"bad scheduler input")
    mean=distance_m/T
    rate=(capacity-max(target,RULE["ref_min"]))/T
    mean_below_terminal=mean<target-25.  # indicative tension only, not an infeasibility declaration
    w=level
    if T>RULE["minimum_time"] and level:
        if t<RULE["early_end"] and mean_below_terminal and rate<RULE["early_coast"]:
            w=min(level,2)
        elif t>=RULE["early_end"] and not mean_below_terminal and rate<RULE["terminal_rate"]:
            w=max(0,level-(RULE["max_trim"] if rate<.48 else 1))
    r=ratio
    if w<level:
        goal=min(max(ratio,.60),.84)
        r=min(cap,ratio+min(max(goal-ratio,-RULE["pressure_step"]),RULE["pressure_step"]))
    return dict(mean_required=mean,rate=rate,level=w,ratio=r,capacity=capacity)


def choose(env,actor):
    base=int(actor.action(env))
    req=actor.decision_log[-1]
    distance=env.target.range_km-env.range_km()
    v=env.target.speed_mps
    slack=e._headroom(env,distance,v)
    capacity=slack["speed_upper_slack_mps"]+v-env.w["hit"]["speed_mps"]
    k=e.phase(env.t,actor.phases)
    ratio=req["capped"][k]
    cap=float((1.-actor.q_margin)*env.k_rho())
    g=limit(env.t,distance*1000,v,capacity,ratio,base%6,cap)
    out=base
    cl=req["continuous_cl"]
    if g["level"]!=base%6:
        u=e.cap_q_ratio(actor.u,3,env.k_rho(),actor.q_margin)
        u[k]=g["ratio"]
        u[k+3]=env.w["w_levels"][g["level"]]
        cl,w=e.planned_target(env,u,actor.phases,"r")
        out=int(e.action_to_target(env,cl,w))
        require(out%6==g["level"] and u[k]<=cap,"uncapped control")
    req.update(original=base,action=out,delta_cl=env.w["cl_levels"][out//6],requested_w=env.w["w_levels"][out%6],
               applied_continuous_cl=cl,applied_r=g["ratio"],base_r=ratio,density_cap=cap,phase=k,
               headroom=slack,energy=g,distance_m=distance*1000)
    return out


def gate(c,h,mach,now,trace):
    if c.status!=e.PASS:
        return c
    alt_start=h-20000.
    need_h=min(RULE["altitude_buffer_m"],alt_start)
    need_m=min(RULE["mach_buffer"],mach-3.5)
    audit=c.info["precommit_audit"]
    hh,mm=zip(*[(audit[k]["margins"]["altitude_lower"]*1e4,audit[k]["margins"]["mach_lower"])
                 for k in ("actual","dense")])
    require(audit["valid"] and all(math.isfinite(x) for x in (*hh,*mm,h,mach)),"incomplete margins")
    low_h=min(hh)<need_h-1e-6
    low_m=min(mm)<need_m-1e-10
    if not low_h and not low_m:
        return c
    reason=HEIGHT_FILTER if low_h else e.FILTER
    trace.append(dict(t=now,proof_id=c.proof_id,index=c.action,proof_key=c.key,
                      altitude=low_h,mach=low_m,reason=reason,original_status=c.status,
                      required_h=need_h,required_m=need_m,h=h,M=mach,original_precommit=audit))
    return replace(c,status=e.UNKNOWN,failure=dict(reason=reason,original_status=c.status,
                   h_min=min(hh),mach_min=min(mm),required_h=need_h,required_m=need_m))


@contextmanager
def install(cert,trace):
    original=cert.certify
    tag=dict(cert.tag)
    def safer(i):
        c=original(i)
        if c.status!=e.PASS:
            return c
        h,v=cert.env.x[:2]
        m=v/float(cert.env.ocp.plant.atmosphere.speed_of_sound(h))
        return gate(c,float(h),float(m),float(cert.env.t),trace)
    try:
        cert.cache.clear()
        cert.tag["bounded_selection"]=digest(RULE)
        cert.certify=safer
        yield
    finally:
        cert.cache.clear()
        cert.certify=original
        cert.tag.clear()
        cert.tag.update(tag)


class Recorder(e.Decisions):
    def write(self,record):
        super().write(record)
        a=record["execution_nominal_audit"]
        if record["execution"] is None:
            self.events[-1]["altitude"]=None
            return
        require(a["valid"],"bad nominal execution")
        self.events[-1]["altitude"]=dict(
            nominal=min(float(min(a[k]["samples"][0])) for k in ("actual","dense")),
            truth=float(min(record["execution"]["truth_rollout"]["samples"][0])),
            start=float(record["before"]["x"][0]),
            M=record["before"]["x"][1]/float(e.core(False)["env"].ocp.plant.atmosphere.speed_of_sound(
                record["before"]["x"][0])))


def simulate(c,p):
    sim=e.runtime()
    start=time.perf_counter()
    env=e.actors.Flight(c,True)
    actor=e.actors.Student(env,p)
    plans,trace=[],[]
    env._evidence=sink=Recorder([])
    with install(e.core(False)["certifier"],trace):
        while not env.done:
            a=choose(env,actor)
            if env.t%48==0:
                plans.append([env.t,actor.u.tolist()])
            env.step(a)
    env._evidence=None
    r=flight_result(env,time.perf_counter()-start)
    r.update(case_id=c["case_id"],method=e.NET,stratum=c["case_id"][-1],scenario_id=c["scenario_id"],
        controller=dict(kind=e.NET,cycles=actor.cycles,geometry=None,morph=True,certifier_q_margin=e.Q,
        policy_sha256=p["sha256"],inference_wall_s=actor.inference_wall_s,continuation="bounded",rule=digest(RULE)))
    return json_value(dict(row=r,steps=env.log,execution=env.execution_log,transactions=sink.events,
        requests=actor.decision_log,start_index=int(sim.start),certified_cl_values=list(sim.cl_actions),
        plans=plans,labels=[],screen=trace))


def validate(x,c,p):
    e.actors.validate_record(x,c,e.NET,p["sha256"],True)
    r=x["row"]
    require(r["controller"]["rule"]==digest(RULE) and r["controller"]["continuation"]=="bounded",
            "wrong rule")
    for q in x["requests"]:
        g=limit(q["t"],q["distance_m"],c["target"]["speed_mps"],q["energy"]["capacity"],
                q["base_r"],q["original"]%6,q["density_cap"])
        require(q["energy"]==g and g["level"]==q["action"]%6 and q["applied_r"]==g["ratio"]
                and (q["action"]==q["original"] or g["level"]<q["original"]%6),"bad request")
    denied=[]
    actual=[]
    for tx,ex in zip(x["transactions"],x["execution"],strict=True):
        require(tx["t"]==ex["t"] and tx["CL_raw"]==ex["certified_cl"]
                and tx["channel"]==ex["channel"],"inconsistent commit")
        for ids,rs in zip(tx["checked"],tx["reasons"],strict=True):
            denied.extend((tx["t"],i,code) for i,code in zip(ids,rs,strict=True)
                          if code in (e.FILTER,HEIGHT_FILTER))
        h=tx["altitude"]
        if ex["committed"]:
            require(h["nominal"]>=min(h["start"],20000+RULE["altitude_buffer_m"])-1.01e-6 and
                    tx["mach"]["nominal"]>=min(h["M"]-3.5,RULE["mach_buffer"])-1.01e-10,
                    "unprotected execution")
            actual.append(h["truth"])
        else:
            require(h is None and tx["mach"] is None,"fabricated execution")
    if actual:
        require(abs((min(actual)-20000.)/10000.-r["evidence_stats"]["minimum_margins"]["altitude_lower"])<1e-10,
                "altitude statistics mismatch")
    require(denied==[(q["t"],q["index"],q["reason"]) for q in x["screen"]],"screen trace mismatch")
    return e.summarize_mach(x["transactions"],r["evidence_stats"])
