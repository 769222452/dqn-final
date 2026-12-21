"""Frozen v12 with optional energy scheduling and an extra precommit Mach screen.

No hidden atmosphere, realized future state, training labels, or task IDs enter
the policy. Both changes operate outside the solver and independent audits.
"""
from contextlib import contextmanager
from dataclasses import replace
import math
import time

from return_study.records import require, digest
from return_study.observables import _headroom
from timing_study.flight import Decisions
from timing_study.margins import summarize_mach
from app.contract import CFG, NET, Q, runtime
from experiments.v4r.paired_admission_20261216 import actors
from target_rl.chain import core
from target_rl.plan_evidence import flight_result, json_value
from target_rl.joint_plan import planned_target, action_to_target, phase
from target_rl.v4r import policy_control as pc
from target_rl.v4r.drag_residual import cap_q_ratio
from certified_flight.certification import PASS, UNKNOWN

ARMS=("base","brake","margin","joint")
BUFFER=0.0005
FILTER="MACH_RESERVE_NOT_MET"
SETTINGS=dict(buffer=BUFFER, floor=3.5, reserve_reference=1050., speed_trim=6.,
              cut_off_remaining_s=168, eco_r=[.60,.84],blend=.5,coast=.50,per_level=.08)


def governor(time_left, distance_m, speed_goal, capacity, nominal_r, base_level, density_cap):
    """An optimistic speed bound and a linear speed-profile diagnostic, not reachability proofs."""
    require(time_left>0 and 0<=base_level<=5 and
            all(math.isfinite(v) for v in (time_left,distance_m,speed_goal,capacity,nominal_r,density_cap)),
            "bad energy input")
    mean=distance_m/time_left
    desired=max(speed_goal-SETTINGS["speed_trim"],SETTINGS["reserve_reference"])
    by_speed=(capacity-desired)/time_left
    by_distance=2*(capacity-mean)/time_left
    budget=min(by_speed,by_distance)
    max_level=max(0,min(5,math.floor((budget-SETTINGS["coast"])/SETTINGS["per_level"])))
    limited=min(base_level,max_level) if time_left>SETTINGS["cut_off_remaining_s"] else base_level
    lo,hi=SETTINGS["eco_r"]
    adjusted=nominal_r
    if limited<base_level:
        adjusted=min(density_cap,nominal_r+SETTINGS["blend"]*(min(max(nominal_r,lo),hi)-nominal_r))
    return dict(mean_required=mean,capacity=capacity,by_speed=by_speed,by_distance=by_distance,
                max_level=max_level,level=limited,ratio=adjusted)


def act(env,actor,mode):
    a=int(actor.action(env))
    req=actor.decision_log[-1]
    i,j=divmod(a,6)
    d=env.target.range_km-env.range_km()
    v=env.target.speed_mps
    left=env.w["T"]-env.t
    head=_headroom(env,d,v)
    capacity=head["speed_upper_slack_mps"]+v-env.w["hit"]["speed_mps"]
    k=phase(env.t,actor.phases)
    ratio=req["capped"][k]
    cap=float((1-actor.q_margin)*env.k_rho())
    rule=governor(left,d*1000,v,capacity,ratio,j,cap)
    out=a
    requested=ratio
    cl=req["continuous_cl"]
    if mode in ("brake","joint") and rule["level"]!=j:
        out=6*i+rule["level"]
        if mode=="joint":
            corrected=cap_q_ratio(actor.u,3,env.k_rho(),actor.q_margin)
            corrected[k]=requested=rule["ratio"]
            corrected[3+k]=env.w["w_levels"][rule["level"]]
            cl,w=planned_target(env,corrected,actor.phases,"r")
            out=int(action_to_target(env,cl,w))
            require(out%6==rule["level"] and requested<=cap,"invalid capped command")
    req.update(original=a,applied_r=requested,applied_continuous_cl=float(cl),
               action=out,delta_cl=env.w["cl_levels"][out//6],requested_w=env.w["w_levels"][out%6],
               headroom=head,energy=rule,base_r=ratio,density_cap=cap,phase=k)
    return out


def screened(c,initial,trace,now):
    """Retain the stock certificate. Only the selection-layer view may be ineligible."""
    if c.status!=PASS:
        return c
    a=c.info["precommit_audit"]
    vals=[a[k]["margins"]["mach_lower"] for k in ("actual","dense")]
    require(a["valid"] and all(math.isfinite(v) for v in (*vals,initial)),"invalid Mach evidence")
    bound=min(BUFFER,initial)  # both grids include t=0; require no further erosion when already close
    if min(vals)>=bound-1e-10:
        return c
    proof=dict(t=now,index=c.action,proof_id=c.proof_id,before=initial,required=bound,
               original_status=c.status,actual_grid=vals[0],dense_grid=vals[1],
               original_precommit=a,proof_key=c.key)
    trace.append(proof)
    return replace(c,status=UNKNOWN,failure=dict(reason=FILTER,original_status=PASS,
                    required=bound,observed=min(vals)))


@contextmanager
def margin_gate(cert,enabled,trace):
    """Per-flight instance hook. The recorder wraps this method, normal search and commit stay intact."""
    before=cert.certify
    previous=dict(cert.tag)
    cert.cache.clear()
    def probe(action):
        certif=before(action)
        if certif.status!=PASS:
            return certif
        h,v=cert.env.x[:2]
        sound=cert.env.ocp.plant.atmosphere.speed_of_sound(h)
        return screened(certif,float(v/sound)-3.5,trace,float(cert.env.t))
    try:
        if enabled:
            cert.tag["mach_selection"]=dict(version=1,minimum=BUFFER)
            cert.certify=probe
        yield
    finally:
        cert.cache.clear()
        cert.certify=before
        cert.tag.clear()
        cert.tag.update(previous)


def simulate(case,policy,mode):
    require(mode in ARMS,"unknown variant")
    start=time.perf_counter()
    sim=runtime()
    env=actors.Flight(case,True)
    actor=actors.Student(env,policy)
    plans,trace=[],[]
    sink=Decisions([])
    env._evidence=sink
    with margin_gate(core(False)["certifier"], mode in ("joint","margin"), trace):
        while not env.done:
            a=act(env,actor,mode)
            if env.t%48==0:
                plans.append([env.t,actor.u.tolist()])
            env.step(a)
    env._evidence=None
    r=flight_result(env,time.perf_counter()-start)
    ctrl=dict(kind=NET,cycles=actor.cycles,geometry=None,morph=True,certifier_q_margin=Q,
              policy_sha256=policy["sha256"],inference_wall_s=actor.inference_wall_s,
              continuation=mode,rule=digest(SETTINGS))
    r.update(case_id=case["case_id"],method=NET,stratum=case["case_id"][-1],
             scenario_id=case["scenario_id"],controller=ctrl)
    return json_value(dict(row=r,steps=env.log,execution=env.execution_log,transactions=sink.events,
        requests=actor.decision_log,start_index=int(sim.start),certified_cl_values=list(sim.cl_actions),
        plans=plans,labels=[],screen=trace))


def validate(x,c,policy,mode):
    require(mode in ARMS,"unknown mode")
    actors.validate_record(x,c,NET,policy["sha256"],True)
    r=x["row"]
    require(r["controller"]["continuation"]==mode and r["controller"]["rule"]==digest(SETTINGS)
            and r["failure_category"] not in {"NUMERICAL_FAILURE","ENGINEERING_EXCEPTION","OTHER_FAILURE"},
            "wrong arm or engine failure")
    require(len(x["transactions"])==len(x["execution"]),"lost step")
    for tx,e in zip(x["transactions"],x["execution"],strict=True):
        require(tx["t"]==e["t"] and tx["CL_raw"]==e["certified_cl"] and tx["channel"]==e["channel"]
                and (tx["mach"] is not None)==e["committed"],"transaction differs")
    require(sum(e==FILTER for tx in x["transactions"] for group in tx["reasons"] for e in group)
            ==len(x["screen"]),"missing screen evidence")
    for p in x["screen"]:
        require(mode in ("joint","margin") and p["original_status"]==PASS and
                p["required"]==min(BUFFER,p["before"]) and min(p["actual_grid"],p["dense_grid"])<p["required"]-1e-10
                and p["index"]!=x["execution"][int(p["t"]/3)]["certified_index"],"bad screen")
    for req in x["requests"]:
        raw,out=req["original"],req["action"]
        g=req["energy"]
        rule=governor(1200-req["t"],g["mean_required"]*(1200-req["t"]),c["target"]["speed_mps"],
                      g["capacity"],req["base_r"],raw%6,req["density_cap"])
        j=rule["level"] if mode in ("brake","joint") else raw%6
        require(out%6==j and req["applied_r"]==(rule["ratio"] if mode=="joint" else req["base_r"])
                and (out//6==raw//6 or (mode=="joint" and j!=raw%6)),"policy contract mismatch")
    return summarize_mach(x["transactions"],r["evidence_stats"])
