"""Change one permitted lift request, then return to the frozen policy.

No substitute transition model. The full chain still owns every probe and
commit, including during a transition. A separate frozen controller can also
be evaluated closed loop at exactly the checkpoint times used for fitting.
"""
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

from .observables import observe, _headroom
from .records import digest, require


class Decisions:
    """Read existing certificates and truth outputs after each transaction."""

    def __init__(self, prefix):
        self.events = list(prefix)

    def write(self, record):
        executed = record["execution"]
        info = executed["info"] if executed else {}
        pools = record["pools"]
        self.events.append(json_value(dict(
            t=record["before"]["t"],
            checked=[p["checked"] for p in pools],
            reasons=[[p["reasons"][j] for j in p["checked"]] for p in pools],
            **{k: info.get(k) for k in (
                "transition_started", "transition_locked", "fraction_start", "fraction_end",
                "CL_raw", "CL_cmd", "executed_CL_mean", "channel", "execution_audit_min_margin",
            )},
            oracle_events=len(record["oracle_events"]),
        )))


def capture(flight, actor):
    # After the student has planned but BEFORE the selected action is stepped.
    state = snapshot_flight(flight)
    # Prefix traces are retained once, in the parent; the hash binds all of them.
    for name in ("log", "execution_log"):
        del state["attributes"][name]
    return dict(state=state, retained=actor.u.tolist(), next_cycle=actor.next_cycle,
                cycles=actor.cycles, base=actor.decision_log[-1]["action"])


def restart(parent, t, policy):
    checkpoint = parent["snapshots"][str(t)]
    s = deepcopy(checkpoint["state"])
    index = t // 3
    s["attributes"]["log"] = deepcopy(parent["steps"][:index])
    s["attributes"]["execution_log"] = deepcopy(parent["execution"][:index])
    restored = restore_flight(s)
    # Reattach the original instrumented subtype, without executing __init__
    # or regenerating a field, geometry, predictor, controller or initial state.
    env = actors.Flight.__new__(actors.Flight)
    env.__dict__.update(vars(restored))
    require(env.t == t and not env.done and env._truth_identity == truth_identity(env)
            and digest(snapshot_flight(env)) == digest(s), "inexact state restoration")
    actor = actors.Student(env, policy)
    actor.u = np.array(checkpoint["retained"], float)
    actor.next_cycle = checkpoint["next_cycle"]
    actor.cycles = checkpoint["cycles"]
    actor.decision_log = deepcopy(parent["requests"][:t // 12 + 1])
    require(actor.decision_log[-1]["action"] == checkpoint["base"]
            and actor.u.tolist() == actor.decision_log[-1]["retained"]
            and actor.cycles == t // 48 + 1 and actor.next_cycle == actor.cycles * 48,
            "controller memory mismatch")
    return env, actor


def take(env, actor, obs, slot):
    original = actor.decision_log[-1]
    require(type(slot) is int and 0 <= slot < 5
            and original["action"] == obs["actions"][0], "invalid replacement")
    move = obs["actions"][slot]
    require(move % 6 == original["action"] % 6 and move // 6 == obs["levels"][slot],
            "morph permission or lift level changed")
    # Keep both the unmodified proposal and the request actually sent.
    original.update(base_action=original["action"], base_delta_cl=original["delta_cl"],
                    action=move, delta_cl=CFG["actions"]["cl_levels"][move // 6])
    env.step(move)


def simulate(case, policy, times, *, parent=None, t=None, slot=None, selector=None,
             method="base", collect=False):
    start = time.perf_counter()
    sim = runtime()
    core(False)["certifier"].cache.clear()
    cold = parent is None
    if cold:
        require(slot is None and t is None, "unexpected intervention")
        env = actors.Flight(case, True)
        actor = actors.Student(env, policy)
        plans, windows = [], []
        sink = Decisions([])
    else:
        require(not collect and selector is None and t in times, "invalid branch")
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
        if collect:
            snapshots[str(now)] = capture(env, actor)
        selected = slot if resuming else (selector.select(method, view["features"])
                                          if selector is not None else 0)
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


def same_baseline(parent, result):
    # Wall-clock metrics, compiler state, evidence-pool IDs are not physics.
    for key in ("requests", "steps", "plans", "execution", "transactions", "windows", "margins"):
        require(digest(result[key]) == digest(parent[key]), "baseline replay differs: "+key)
    for key in ("G", "hit", "failure_category", "dD_km", "dV_mps", "t_end",
                "min_margin", "n_switches", "reason", "violated_constraints"):
        require(result["row"][key] == parent["row"][key], "baseline outcome differs: "+key)


def validate(result, case, policy, times, *, parent=None, t=None, slot=None, selector=None,
             method="base", collect=False):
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
    require(set(result["snapshots"]) == ({str(k) for k in ticks} if collect else set()),
            "incomplete checkpoints")
    if parent is not None:
        require(t in ticks and result["steps"][:t//3] == parent["steps"][:t//3]
                and result["execution"][:t//3] == parent["execution"][:t//3],
                "prefix drift")
        if slot == 0:
            same_baseline(parent, result)
    for w in result["windows"]:
        now=w["t"]
        obs = w["obs"]
        expected = slot if t == now else (selector.select(method, obs["features"])
                                          if selector is not None else 0)
        require(type(w["selected"]) is int and w["selected"] == expected, "wrong chosen slot")
        req=requests[now//12]
        a=obs["actions"]
        require(len(a)==5 and sorted(a)==[6*i+a[0]%6 for i in range(5)]
                and obs["levels"]==[i//6 for i in a] and a[1:]==sorted(a[1:])
                and a[0]==req["base_action"] and a[expected]==req["action"], "action mismatch")
        j=now//3
        diag=obs["diagnostics"][expected]
        require(diag["cl_target"]==ex[j]["cl_target"], "command did not reach execution")
        if trans[j]["checked"] and trans[j]["checked"][0]:
            require(trans[j]["checked"][0][0]==diag["first_index"], "preference order drift")
