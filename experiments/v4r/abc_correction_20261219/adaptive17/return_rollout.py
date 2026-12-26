"""One retained-plan intervention, then the same frozen policy in closed loop.

The simulator has process-local mutable certificate/selector state. Each worker
runs flights sequentially, replaying the entire prefix with the ordinary hooks.
No hidden truth state, outcomes or teacher decisions are inputs to the actor.
"""
from copy import deepcopy
from itertools import zip_longest
import math
import re

from . import flights, refine_actor
from .arm import FIXED
from .contract import c, ca, check, digest, np, pc
from ars17.verify_pairs import nearest
from .open_initial import initial_cl as _initial_cl
from target_rl.plan_evidence import snapshot_flight
from target_rl.scenario import Target

SCHEMA = "adaptive17/return-rollout/1"


def _vector(values, n=6):
    check(isinstance(values, list) and len(values) == n and
          all(type(x) in (int, float) and math.isfinite(x) for x in values), "invalid finite vector")
    return np.asarray(values, float)


def bounds(prev):
    """Absolute feasible retained-plan box. No increment constraint at t=0."""
    lo, hi = pc.bounds(c.CFG)
    if FIXED:
        # Project before de-duplication. Preserve the network's finite scale.
        lo, hi = lo.copy(), hi.copy()
        lo[3:] = hi[3:] = 0.
    if prev is None:
        return lo, hi
    x = _vector(list(prev) if not isinstance(prev, np.ndarray) else prev.tolist())
    check(((lo <= x) & (x <= hi)).all(), "previous plan outside parameter box")
    return np.maximum(lo, x - pc.DELTA), np.minimum(hi, x + pc.DELTA)


def _inputs(case, h, intervention):
    check(case["split"] == "fit" and case["stream"] == c.SEED, "counterfactuals require fit cases")
    check(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h), "bad frozen actor id")
    p = flights.model(h)
    refine_actor._inputs(case, p, {"mode": "base"})
    check(p["sha256"] == h and p["delta"] == pc.DELTA.tolist(), "wrong actor or correction box")
    if intervention is not None:
        check(isinstance(intervention, dict) and set(intervention) == {"index", "action"} and
              type(intervention["index"]) is int and
              0 <= intervention["index"] < c.CFG["mission"]["duration_s"] / pc.CYCLE,
              "invalid intervention index")
        x = _vector(intervention["action"])
        lo, hi = bounds(None)
        check(((lo <= x) & (x <= hi)).all(), "action outside parameter box")
    return p


def _selected(intervention, i, prev, base):
    if intervention is None or intervention["index"] != i:
        return base
    lo, hi = bounds(prev)
    action = _vector(intervention["action"])
    check(((lo <= action) & (action <= hi)).all(), "action outside correction box")
    check(not np.array_equal(action, base), "unchanged intervention")
    return action


def _student_factory(decisions, intervention):
    class Once(ca.Student):
        def plan(self, env):
            i = len(decisions)
            check(i == self.cycles and env.t == self.next_cycle == i * pc.CYCLE, "unexpected plan clock")
            prev = None if self.u is None else self.u.tolist()
            obs = pc.observe(env, self.learned, pc.U0 if self.u is None else self.u)
            # Digest only: hidden plant state must never be consumed as features.
            state = snapshot_flight(env, include_evidence=False)
            state_hash = digest(dict(plant=state, policy=self.policy["sha256"], prev=prev,
                                     cycles=self.cycles, next_cycle=self.next_cycle))
            base = super().plan(env)
            action = _selected(intervention, i, prev, base)
            decisions.append(dict(index=i, t=env.t, prev=prev, obs=obs.tolist(), base=base.tolist(),
                                  action=action.tolist(), state_sha256=state_hash))
            # PolicyController.action retains this plan as self.u. Its next
            # correction sees the changed plan, new state and updated estimator.
            return action
    return Once


def simulate(case, h, intervention=None):
    """Replay one fit case. Retain an early failure even if the requested clock was missed."""
    _inputs(case, h, intervention)
    decisions = []
    original = ca.fly

    def fly(*args, **kwargs):
        return original(*args, student=_student_factory(decisions, intervention), **kwargs)

    try:
        ca.fly = fly
        d = flights.simulate(case, h, c.NET)
    finally:
        ca.fly = original
    record = dict(schema=SCHEMA, case=deepcopy(case), actor=h, intervention=deepcopy(intervention),
                  reached=intervention is None or intervention["index"] < len(decisions),
                  data=d, decisions=decisions)
    record["sha256"] = digest(record)
    verify(record, case, h, intervention)
    return record


def _check_decisions(d, decisions, case, p, intervention):
    target = case["target"]
    distance, speed = target["range_km"], target["speed_mps"]
    x0 = c.core(False)["x0"].copy()
    x0[0] += case["scenario"]["dh"]
    x0[1] += case["scenario"]["dv"]
    lift = _initial_cl(Target(**target))
    a = c.CFG["actions"]
    first = d["requests"][0]
    dc = a["cl_levels"][nearest(a["cl_levels"], first["continuous_cl"] - lift)]
    check(dc == first["delta_cl"] and np.clip(lift + dc, *a["cl_clip"]) == d["execution"][0]["cl_target"],
          "initial lift mapping")
    lo, hi = bounds(None)
    heads = [[np.asarray(w, float) for w in p[name]] for name in ("plan_head", "correction_head")]
    check(len(decisions) == len(d["plans"]) > 0, "missing student decision")
    prev = None
    for i, ((clock, retained), q) in enumerate(zip(d["plans"], decisions, strict=True)):
        check(q["t"] == clock == i * pc.CYCLE and type(q["index"]) is int and q["index"] == i
              and q["prev"] == prev and re.fullmatch("[0-9a-f]{64}", q["state_sha256"]), "clock or memory")
        obs = q["obs"]
        x = _vector(obs, pc.OBS_DIM)
        h, v, gamma, s, cl, w = d["steps"][16*i - 1][2:8] if i else [*x0, lift, 0.]
        state = [(h-40000.)/1e4, (v-2400.)/800., gamma/.1, clock/1200.,
                 (distance-(s-x0[3])/1000.)/1000., (v-speed)/500.]
        check(np.allclose(x[:6], state, atol=1e-12, rtol=0.) and
              obs[11:13] == [distance/1000., speed/1000.] and obs[15:18] == [w, 10.*cl, 0.] and
              obs[18] in (0., 1.) and obs[19:22] == [float(j == pc.phase(clock, p["phases"])) for j in range(3)]
              and obs[22] == w and obs[-6:] == (pc.U0.tolist() if prev is None else prev),
              "observation inconsistent with execution")
        mean, sd = pc.feature_scale(p, initial=not i)
        z = pc.forward(heads[int(i > 0)], ((x-mean)/sd)[None, :])[0][0]
        proposal = (np.clip(np.asarray(prev) + pc.squash(z, -pc.DELTA, pc.DELTA), lo, hi)
                    if i else pc.squash(z, lo, hi))
        base = _vector(q["base"])
        check(np.allclose(base, proposal, atol=1e-12, rtol=1e-12), "frozen network proposal drift")
        expected = _selected(intervention, i, prev, base)
        check(q["action"] == retained and np.array_equal(_vector(q["action"]), expected),
              "retained action or intervention drift")
        prev = retained


def verify(record, case, h, intervention=None):
    """Recheck a stored receipt without replaying its dynamics or consulting the teacher."""
    check(record["sha256"] == digest({k: v for k, v in record.items() if k != "sha256"}),
          "rollout digest mismatch")
    p = _inputs(case, h, intervention)
    d, decisions = record["data"], record["decisions"]
    check(record["schema"] == SCHEMA and record["actor"] == h and record["case"] == case
          and record["intervention"] == intervention and
          record["reached"] is (intervention is None or intervention["index"] < len(decisions)),
          "wrong rollout identity")
    row = flights.check_flight(d, case, h, c.NET)
    check(d["labels"] == [] and not {"teacher_sha256", "teacher_s", "teacher_cycles"}.intersection(row["controller"]),
          "teacher used for a student continuation")
    refine_actor._transitions(d)
    _check_decisions(d, decisions, case, p, intervention)
    return row


def _first(a, b, fields):
    for i, (x, y) in enumerate(zip_longest(a, b)):
        if x is None or y is None or any(x[k] != y[k] for k in fields):
            return i
    return None


def paired(reference, branch, case, h, intervention):
    """Compare equal-state suffixes at the request, certificate and plant levels separately."""
    check(intervention is not None, "missing intervention")
    baseline = verify(reference, case, h)
    trial = verify(branch, case, h, intervention)
    i = intervention["index"]
    original, changed = reference["decisions"], branch["decisions"]
    check(i < len(original) and branch["reached"], "intervention not reached")
    check(original[:i] == changed[:i] and
          all(original[i][k] == changed[i][k] for k in ("state_sha256", "obs", "prev", "base")),
          "different pre-intervention state or controller")
    a, b = reference["data"], branch["data"]
    for key, n in (("plans", i), ("requests", 4*i), ("execution", 16*i), ("steps", 16*i)):
        check(a[key][:n] == b[key][:n], "counterfactual prefix drift " + key)
    request = _first(a["requests"], b["requests"], ("action",))
    execution = _first(a["execution"], b["execution"], ("committed", "certified_index", "source", "target"))
    trajectory = _first(a["steps"], b["steps"], (2, 3, 4, 5))
    return dict(request_changed=request is not None, execution_changed=execution is not None,
                trajectory_changed=trajectory is not None,
                memory_changed=i+1 < min(len(original), len(changed)) and original[i+1]["prev"] != changed[i+1]["prev"],
                first_request_s=None if request is None else request*12,
                first_execution_s=None if execution is None else execution*3,
                advantage=trial["G"] - baseline["G"])
