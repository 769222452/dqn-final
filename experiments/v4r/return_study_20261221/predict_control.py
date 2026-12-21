"""Frozen actor + bounded requests + local, plan-aware comparisons before commit."""
import math
import time
from target_rl.joint_plan import nearest_index, nominal_prediction
import reserve_control as v2
from reserve_control import e
from return_study.records import digest, require

RULE=dict(parent=v2.RULE, start=600, cadence=24, early_cadence=48,
          ratio_step=.025, floor=.30, max_change=1, min_improvement=.055,
          reserve_mach=.025, speed_scale=25., distance_scale=5.,
          short_s=96, end=1188, revision=3)


def active(t,d,goal):
    # Monitor the speed floor before the last plan phase. Cover early range/speed tension separately.
    return t<=RULE["end"] and ((t>=RULE["start"] and t%RULE["cadence"]==0)
        or (t<RULE["start"] and t%RULE["early_cadence"]==0 and d/(1200-t)<goal-25))


def continuation(t,phases,capped,r,level,levels):
    # The certified interface updates every 12 s, including at the two phase boundaries.
    dates=tuple(12*math.ceil(x/12) for x in phases)
    cuts=sorted(set([t+12,*dates]))
    cuts=[x for x in cuts if t<x<1200]
    rs,ws=[r],[levels[level]]
    for s in cuts:
        j=e.phase(s,dates)
        rs.append(capped[j])
        ws.append(levels[nearest_index(levels,capped[3+j])])
    return cuts,rs+ws


def score(d,v,margin):
    # Dead band for near-target outcomes. Preserve the original hit check in execution.
    x,y=abs(d)/5.,abs(v)/25.
    z=max(0.,(RULE["reserve_mach"]-margin)/RULE["reserve_mach"])
    return max(x,y)+.2*(x+y)+1.4*z*z


def choose_index(rows):
    require(rows and len({p["a"] for p in rows})==len(rows),"duplicate comparison")
    base=rows[0]
    usable=[(k,p) for k,p in enumerate(rows) if p["valid"]]
    if not usable:
        return 0
    require(all(math.isfinite(p["cost"]) for _,p in usable),"non-finite forecast")
    if base["valid"] and base["settled"]:
        return 0
    k,p=min(usable,key=lambda z:z[1]["cost"])
    if base["valid"] and base["cost"]-p["cost"]<RULE["min_improvement"]:
        return 0
    return k


def candidates(env,q):
    k=q["phase"]
    b=q["action"]
    w=b%6
    r=q["applied_r"]
    levels=env.w["w_levels"]
    seen=set()
    # Pressure may move independently at zero brake. Deduplicate *after* CL and w quantisation.
    for dr,dw in ((0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1)):
        j=w+dw
        if not 0<=j<=5:
            continue
        y=min(q["density_cap"],max(min(r,RULE["floor"]),r+dr*RULE["ratio_step"])) if dr else r
        u=list(q["capped"])
        u[k],u[3+k]=y,levels[j]
        cl,wl=e.planned_target(env,u,[400.,800.],"r")
        a=int(e.action_to_target(env,cl,wl))
        if a in seen or abs(a//6-b//6)>RULE["max_change"]:
            continue
        require(a%6==j and y<=q["density_cap"]+1e-12,"uncapped candidate")
        seen.add(a)
        yield dict(a=a,r=float(y),cl=float(cl),
                   preferred=env.preferred_chain_cl(env.cl_t+env.w["cl_levels"][a//6]))


def forecast(env,actor,q,trial,build,short=False):
    a=trial["a"]
    dates,u=continuation(env.t,actor.phases,q["capped"],trial["r"],a%6,env.w["w_levels"])
    saved=[]
    def copy(x):
        vehicle=build(x)
        vehicle.trace=[]
        saved.append(vehicle)
        return vehicle
    length=RULE["short_s"] if short else None
    f=nominal_prediction(env,u,dates,"r",horizon=length,copy=copy)
    p=saved[0]
    h=p.w["model"].atm
    ok=f["complete"]
    info=dict(valid=bool(ok),t_end=f["t_end"],reason=f["reason"],error=f["error"],cost=None,
              settled=False,margin=None,dD=None,dV=None)
    if not ok:
        return info
    margin=min(y[2]/h.speed_of_sound(y[1]) for y in p.trace)-3.5
    d=f["endpoint"][0]-env.target.range_km
    v=f["endpoint"][1]-env.target.speed_mps
    require(all(math.isfinite(z) for z in (margin,d,v)),"invalid nominal plan")
    info["margin"]=float(margin)
    if short:
        # Short horizon is used only when all full-horizon predictions stop prematurely.
        # Compare the actual predicted Mach headroom, never treat a partial endpoint as terminal.
        info.update(delta_range_km=f["endpoint"][0]-env.range_km(),end_mps=f["endpoint"][1],
                    cost=-float(margin)/RULE["reserve_mach"])
    else:
        info.update(dD=d,dV=v,cost=score(d,v,margin),
            settled=bool(abs(d)<=5 and abs(v)<=25 and margin>=RULE["reserve_mach"]))
    return info


def choose(env,actor):
    old=v2.choose(env,actor)
    q=actor.decision_log[-1]
    q.update(v2_action=old,v2_ratio=q["applied_r"],v2_cl=q["applied_continuous_cl"],
             prediction=None)
    if not active(env.t,q["distance_m"],env.target.speed_mps):
        return old
    start=time.perf_counter()
    build,scale=actor.learned.nominal_copy_factory(env)
    trials=list(candidates(env,q))
    require(trials and trials[0]["a"]==old,"missing V2 reference")
    for p in trials:
        p.update(forecast(env,actor,q,p,build))
    short=None
    idx=choose_index(trials)
    if not any(p["valid"] for p in trials) and env.t+RULE["short_s"]<1200:
        short=[dict(a=p["a"],**forecast(env,actor,q,p,build,True)) for p in trials]
        # Fallback requires a complete common horizon, current bounds at risk and a real gain.
        if short[0]["valid"] and short[0]["margin"]<.05:
            idx=choose_index(short)
    pick=trials[idx]
    a=pick["a"]
    q.update(action=a,applied_r=pick["r"],applied_continuous_cl=pick["cl"],
             requested_w=env.w["w_levels"][a%6],delta_cl=env.w["cl_levels"][a//6],
             prediction=dict(trials=trials,short=short,choice=idx,scale=scale,wall_s=time.perf_counter()-start))
    return a


def simulate(c,p):
    sim=e.runtime()
    start=time.perf_counter()
    env=e.actors.Flight(c,True)
    actor=e.actors.Student(env,p)
    plans,trace=[],[]
    env._evidence=sink=v2.Recorder([])
    with v2.install(e.core(False)["certifier"],trace):
        while not env.done:
            a=choose(env,actor)
            if env.t%48==0:
                plans.append([env.t,actor.u.tolist()])
            env.step(a)
    env._evidence=None
    r=e.flight_result(env,time.perf_counter()-start)
    r.update(case_id=c["case_id"],method=e.NET,stratum=c["case_id"][-1],scenario_id=c["scenario_id"],
        controller=dict(kind=e.NET,cycles=actor.cycles,geometry=None,morph=True,certifier_q_margin=e.Q,
        policy_sha256=p["sha256"],inference_wall_s=actor.inference_wall_s,continuation="predict",rule=digest(RULE)))
    return e.json_value(dict(row=r,steps=env.log,execution=env.execution_log,transactions=sink.events,
        requests=actor.decision_log,start_index=int(sim.start),certified_cl_values=list(sim.cl_actions),
        plans=plans,labels=[],screen=trace))


def validate(x,c,p):
    e.actors.validate_record(x,c,e.NET,p["sha256"],True)
    r=x["row"]
    require(r["controller"]["rule"]==digest(RULE) and r["controller"]["continuation"]=="predict","wrong revision")
    for q in x["requests"]:
        g=v2.limit(q["t"],q["distance_m"],c["target"]["speed_mps"],q["energy"]["capacity"],
                   q["base_r"],q["original"]%6,q["density_cap"])
        require(g==q["energy"] and q["v2_action"]%6==g["level"] and q["v2_ratio"]==g["ratio"],"parent drift")
        a=q["action"]
        record=q["prediction"]
        require((record is not None)==active(q["t"],q["distance_m"],c["target"]["speed_mps"]),"wrong cadence")
        if record is None:
            require(a==q["v2_action"] and q["applied_r"]==q["v2_ratio"],"unlogged intervention")
            continue
        trials=record["trials"]
        require(trials[0]["a"]==q["v2_action"] and trials[0]["r"]==q["v2_ratio"],"no reference")
        for z in trials:
            require(0<=z["a"]<30 and z["r"]<=q["density_cap"]+1e-12 and
                    abs(z["a"]//6-q["v2_action"]//6)<=1 and abs(z["a"]%6-q["v2_action"]%6)<=1,
                    "invalid candidate")
            if z["valid"]:
                require(z["t_end"]==1200 and z["cost"]==score(z["dD"],z["dV"],z["margin"]),"score mismatch")
            else:
                require(z["cost"] is None and z["dD"] is None and z["dV"] is None,"partial as terminal")
        k=choose_index(trials)
        short=record["short"]
        require((short is not None)==(not any(z["valid"] for z in trials) and q["t"]+RULE["short_s"]<1200),
                "wrong fallback")
        if short is not None:
            require([z["a"] for z in short]==[z["a"] for z in trials] and
                    all(z["dD"] is None and z["dV"] is None and (not z["valid"] or
                        (z["t_end"]==q["t"]+RULE["short_s"] and z["cost"]==-z["margin"]/RULE["reserve_mach"]))
                        for z in short),"short forecast mixup")
            if short[0]["valid"] and short[0]["margin"]<.05:
                k=choose_index(short)
        require(k==record["choice"] and trials[k]["a"]==a and trials[k]["r"]==q["applied_r"],"selection mismatch")
    screen=[]
    for tx,ex in zip(x["transactions"],x["execution"],strict=True):
        require(tx["t"]==ex["t"] and tx["CL_raw"]==ex["certified_cl"] and tx["channel"]==ex["channel"],"commit")
        for ids,rs in zip(tx["checked"],tx["reasons"],strict=True):
            screen.extend((tx["t"],i,code) for i,code in zip(ids,rs,strict=True) if code in (e.FILTER,v2.HEIGHT_FILTER))
        h=tx["altitude"]
        if ex["committed"]:
            require(h["nominal"]>=min(h["start"],20000+v2.RULE["altitude_buffer_m"])-1.01e-6 and
                    tx["mach"]["nominal"]>=min(h["M"]-3.5,v2.RULE["mach_buffer"])-1.01e-10,"protection changed")
    require(screen==[(z["t"],z["index"],z["reason"]) for z in x["screen"]],"lost screening")
    return e.summarize_mach(x["transactions"],r["evidence_stats"])
