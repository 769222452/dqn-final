from __future__ import annotations

from copy import deepcopy
import time

import numpy as np

from app.contract import CFG, NET, Q, runtime
from experiments.v4r.paired_admission_20261216 import actors
from target_rl.chain import core
from target_rl.plan_evidence import (
    flight_result, json_value, restore_flight, snapshot_flight, truth_identity,
)

from return_study.observables import observe, _headroom
from return_study.records import digest, require



from return_study import trajectory as ref
from return_study.trajectory import restart, take, capture, same_baseline
from .margins import step_mach, summarize_mach

STARTS = (192,384,576)
ARMS = ((0,0),(-1,12),(1,12),(-1,48),(1,48))
WINDOW = [t+j for t in STARTS for j in range(0,48,12)]


class Decisions(ref.Decisions):
    def write(self, record):
        super().write(record)
        require(record["before"]["chain_state"]["transition"].duration==8, "wrong transition")
        self.events[-1]["mach"]=step_mach(record)


def choose(levels, now, start, direction, length):
    require((direction,length) in ARMS and (start in STARTS or
            (start is None and direction==0)), "unregistered arm")
    require(sorted(levels)==list(range(5)), "incomplete level set")
    if start is None or not (start<=now<start+length):
        return 0
    idx=max(0,min(4,levels[0]+direction))
    return levels.index(idx)


def validate_arm(parent, t, direction, length):
    require(type(direction) is int and type(length) is int and (direction,length) in ARMS,
            "invalid direction or duration")
    if parent is None:
        require(t is None and (direction,length)==(0,0), "unexpected cold start")
    else:
        require(type(t) is int and t in STARTS and str(t) in parent["snapshots"],
                "missing decision point")


def simulate(case, policy, *, parent=None, t=None, direction=0, length=0):
    validate_arm(parent,t,direction,length)
    times = WINDOW
    method = "timing"
    collect = parent is None and case["split"]=="fit"
    start = time.perf_counter()
    sim = runtime()
    core(False)["certifier"].cache.clear()
    cold = parent is None
    if cold:
        require((direction,length)==(0,0) and t is None, "unexpected intervention")
        env = actors.Flight(case, True)
        actor = actors.Student(env, policy)
        plans, windows = [], []
        sink = Decisions([])
    else:
        require(not collect and t in STARTS, "invalid branch")
        env, actor = restart(parent, t, policy)
        plans = deepcopy(parent["plans"][:actor.cycles])
        windows = deepcopy([w for w in parent["windows"] if w["t"] < t])
        sink = Decisions(parent["transactions"][:t//3])
    env._evidence = sink
    margins = [] if cold else deepcopy(parent['margins'][:t // 12])
    snapshots = {}
    inference_s = 0.
    while not env.done:
        now = int(env.t)
        require(env.t == now and now % 12 == 0, "decision clock drift")
        margins.append(dict(t=now, **_headroom(env, env.target.range_km-env.range_km(),
                                                env.target.speed_mps)))
        resuming = not cold and now == t
        if resuming:
            action = parent["snapshots"][str(t)]["base"]
        else:
            action = actor.action(env)
            if now % 48 == 0:
                plans.append([env.t, actor.u.tolist()])
        if now not in times:
            env.step(action)
            continue
        begin = time.perf_counter()
        view = observe(env, action, retained=actor.u)
        if resuming:
            ref = next(w for w in parent["windows"] if w["t"] == t)
            require(digest(view) == digest(ref["obs"]), "snapshot observation mismatch")
        if collect and now in STARTS:
            snapshots[str(now)] = capture(env, actor)
        selected = choose(view["levels"],now,t,direction,length)
        inference_s += time.perf_counter()-begin
        windows.append(dict(t=now, obs=view, selected=selected))
        take(env, actor, view, selected)

    env._evidence = None
    r = flight_result(env, time.perf_counter()-start)
    ctrl = dict(kind=NET, cycles=actor.cycles, geometry=None, morph=True, certifier_q_margin=Q,
                policy_sha256=policy["sha256"], inference_wall_s=actor.inference_wall_s,
                selection_wall_s=inference_s, continuation=method)
    r.update(method=NET, case_id=case["case_id"], stratum=case["case_id"][-1],
             scenario_id=case["scenario_id"], controller=ctrl)
    result = json_value(dict(row=r, steps=env.log, execution=env.execution_log,
                             margins=margins, transactions=sink.events, requests=actor.decision_log,
                             start_index=int(sim.start), certified_cl_values=list(sim.cl_actions),
                             plans=plans, labels=[], windows=windows, snapshots=snapshots))
    return result



def validate(result, case, policy, *, parent=None, t=None, direction=0, length=0):
    validate_arm(parent,t,direction,length)
    times=WINDOW
    method="timing"
    collect=parent is None and case["split"]=="fit"
    actors.validate_record(result, case, NET, policy["sha256"], True)
    require(result["row"]["controller"]["continuation"] == method, "wrong policy role")
    require(result["row"]["failure_category"] not in
            {"ENGINEERING_EXCEPTION", "NUMERICAL_FAILURE", "OTHER_FAILURE"},
            "invalid scientific result; inspect preserved record")
    requests, ex, trans = result["requests"], result["execution"], result["transactions"]
    require(len(trans) == len(ex), "lost transactions")
    for a, e in zip(trans, ex, strict=True):
        require(a["t"] == e["t"] and a["CL_raw"] == e["certified_cl"]
                and a["channel"] == e["channel"], "invalid execution")
    require([m["t"] for m in result["margins"]] == list(range(0,12*len(requests),12)),
            "incomplete energy diagnostics")
    ticks = [k for k in times if k // 12 < len(requests)]
    require(ticks == [w["t"] for w in result["windows"]], "incomplete decision evidence")
    require(set(result["snapshots"]) == ({str(k) for k in ticks if k in STARTS} if collect else set()),
            "incomplete checkpoints")
    if parent is not None:
        require(t in ticks and result["steps"][:t//3] == parent["steps"][:t//3]
                and result["execution"][:t//3] == parent["execution"][:t//3],
                "prefix drift")
        original=next(w["obs"] for w in parent["windows"] if w["t"]==t)
        restored=next(w["obs"] for w in result["windows"] if w["t"]==t)
        require(digest(restored)==digest(original),"different decision state")
        if direction==0:
            same_baseline(parent, result)
    for w in result["windows"]:
        now=w["t"]
        obs = w["obs"]
        expected = choose(obs["levels"],now,t,direction,length)
        require(type(w["selected"]) is int and w["selected"] == expected, "wrong chosen slot")
        req=requests[now//12]
        a=obs["actions"]
        require(len(a)==5 and sorted(a)==[6*i+a[0]%6 for i in range(5)]
                and obs["levels"]==[i//6 for i in a] and a[1:]==sorted(a[1:])
                and req["base_delta_cl"]==CFG["actions"]["cl_levels"][a[0]//6]
                and a[0]==req["base_action"] and a[expected]==req["action"], "action mismatch")
        j=now//3
        diag=obs["diagnostics"][expected]
        require(diag["cl_target"]==ex[j]["cl_target"], "command did not reach execution")
        if trans[j]["checked"] and trans[j]["checked"][0]:
            require(trans[j]["checked"][0][0]==diag["first_index"], "preference order drift")

    require(all(m["state"]["chain_state"]["transition"]["duration"]==8.
                for m in result["snapshots"].values()),"snapshot changed duration")
    for j,q in enumerate(requests):
        require(("base_action" in q)==(j*12 in times) and
                ("base_action" not in q or q["action"]%6==q["base_action"]%6),
                "unexpected intervention")
    return summarize_mach(trans,result["row"]["evidence_stats"])
