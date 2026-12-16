"""Paired fixed and morphing teacher visits and student flights."""

from __future__ import annotations

import json
import time
from collections import Counter
from copy import deepcopy

import numpy as np

from target_rl.chain import core
from target_rl.joint_plan import JointController
from target_rl.plan_evidence import RecordedChainFlight, flight_result, json_value
from target_rl.scenario import Scenario, Target
from target_rl.v4r import paired_evidence as audit
from target_rl.v4r import policy_control as pc
from target_rl.v4r.drag_residual import LearnedDrag, LearnedDragController

from .contract import CFG, LABEL, LOCK, NET, SEEDS, Q, check, runtime, teacher_model


def _plan(u, morph):
    v = np.asarray(u, float)
    check(v.shape == (6,) and np.isfinite(v).all(), "invalid plan")
    check(morph or (v[3:] == 0).all(), "nonzero fixed plan")
    return v


def locked_plan(u):
    return _plan(u, False)


class Teacher(LearnedDragController):
    def __init__(self, env, model):
        self.morph = env.morph
        spec = dict(pc.SPEC, model_sha256=model["sha256"], certifier_q_margin=Q)
        if not self.morph:
            spec.update(kind="legacy_pc_fixed", id="fixed_nn_teacher")
        JointController.__init__(self, spec, env)
        self.learned = LearnedDrag(model)
        self.q_margin = Q
        self.n_r = len(self.phases) + 1
        self.decision_log = []
        check(
            self.legacy.morph is self.morph
            and self.legacy.strong
            and self.legacy._free(0) == list(range(6 if self.morph else 3)),
            "wrong teacher freedoms",
        )

    def _predict(self, env, u, *args, **kw):
        _plan(u, self.morph)
        check(env.morph is self.morph and env.w["drag"].morph is self.morph, "teacher mode drift")
        return super()._predict(env, u, *args, **kw)

    def action(self, env):
        # LearnedDragController.action with the same receipt as PolicyController.action.
        self.prepare(env)
        flown = self._capped(env, self.u)
        cl, wl = pc.planned_target(env, flown, self.phases, "r")
        action = pc.action_to_target(env, cl, wl)
        ic, iw = divmod(int(action), len(env.w["w_levels"]))
        self.decision_log.append(
            dict(
                t=float(env.t),
                morph=env.morph,
                cycle=self.cycles,
                retained=self.u.tolist(),
                capped=flown.tolist(),
                continuous_cl=float(cl),
                continuous_w=float(wl),
                action=int(action),
                delta_cl=float(env.w["cl_levels"][ic]),
                requested_w=float(env.w["w_levels"][iw]),
            )
        )
        return action


class Student(pc.PolicyController):
    def __init__(self, env, policy):
        fit = policy.get("fit_identity")
        check(
            isinstance(fit, dict)
            and policy.get("seed") in SEEDS
            and policy["seed"] == fit.get("fit_seed")
            and ("geometry_lock" not in fit if env.morph else fit.get("geometry_lock") == LOCK),
            "wrong student seed or geometry permissions",
        )
        check(
            policy.get("certifier_q_margin") == Q
            and policy["drag_model"]["sha256"] == teacher_model()["sha256"],
            "wrong student teacher or margin",
        )
        super().__init__(env, policy)
        self.morph = env.morph
        self.decision_log = []

    def plan(self, env):
        check(env.morph is self.morph, "student mode drift")
        if self.u is not None:
            _plan(self.u, self.morph)
        y = _plan(super().plan(env), True)
        if not self.morph:
            y[3:] = 0.0
        return y


class Flight(RecordedChainFlight):
    def __init__(self, case, morph):
        check(type(morph) is bool, "explicit geometry permission required")
        super().__init__(Scenario(**case["scenario"]), Target(**case["target"]), morph=morph)
        self.log = []
        self.execution_log = []
        levels = CFG["actions"]["morph_levels"] if morph else [0.0]
        check(
            self.morph is morph
            and self.w["w_levels"] == levels
            and self.w["drag"].morph is morph
            and not self.phys,
            "wrong plant or predictor",
        )

    def _chain_step(self, level):
        check(self.morph or (level is None and self.w_cur == 0.0), "unauthorized morph request")
        t0 = self.t
        super()._chain_step(level)
        sim = core(False)["env"]
        tr = self.chain_state["transition"]
        check(
            sim.db.ids[sim.start] == LOCK
            and tr.duration == 8.0
            and sim.db.fixed == (None if self.morph else sim.start),
            "physical mode drift",
        )
        if not self.morph:
            check(
                sim.start == tr.source == tr.target and not tr.active(self.t) and self.n_switches == 0,
                "physical lock failed",
            )
        self.log.append(
            [
                t0,
                self.t,
                *self.x,
                self.cl_t,
                self.w_cur,
                int(tr.source),
                int(tr.target),
                self.n_switches,
                self.min_margin,
                self.reason,
            ]
        )


def _visit(env, teacher, actor, initial):
    prev = _plan(pc.U0 if actor.u is None else actor.u, env.morph).copy()
    obs = pc.observe(env, teacher.learned, prev)
    if teacher is not actor:
        # Both optimizer copies must start from the plan the student actually held.
        teacher.u = prev.copy()
        teacher.legacy.u = prev.copy()
    teacher.prepare(env, label_diagnostics=True)
    detail = deepcopy(teacher.last_label_diagnostic)
    raw = _plan(teacher.u, env.morph).copy()
    detail.update(
        raw_delta=(raw - prev).tolist(), label_role="absolute_plan" if initial else "correction"
    )
    target = pc._qualified_training_target(teacher, env, prev, detail, initial=initial)
    _plan(target, env.morph)
    pc.validate_label_record(obs, raw, target, detail["status"], detail, initial=initial)
    return [
        obs.tolist(),
        raw.tolist(),
        target.tolist(),
        detail["status"],
        json.loads(pc._label_trace_json(detail)),
    ]


def fly(case, method, policy, morph, *, student=Student):
    check(
        type(morph) is bool and method in (NET, LABEL) and (method == LABEL or policy is not None),
        "invalid flight role",
    )
    t = time.perf_counter()
    sim = runtime()
    env = Flight(case, morph)
    teacher = Teacher(env, teacher_model()) if method == LABEL else None
    actor = teacher if policy is None else student(env, policy)
    plans, labels = [], []
    while not env.done:
        if teacher is not None and env.t >= teacher.next_cycle - 1e-9:
            labels.append(_visit(env, teacher, actor, initial=not labels))
        action = actor.action(env)
        if env.t % 48 == 0:
            plans.append([env.t, _plan(actor.u, morph).tolist()])
        env.step(action)
    result = flight_result(env, time.perf_counter() - t)
    ctrl = dict(
        kind=method,
        cycles=actor.cycles,
        geometry=None if morph else LOCK,
        morph=morph,
        certifier_q_margin=Q,
    )
    if policy is None:
        ctrl.update(predictions=actor.n_predictions, optimization_wall_s=actor.optimization_wall_s)
    else:
        ctrl.update(policy_sha256=policy["sha256"], inference_wall_s=actor.inference_wall_s)
    if teacher is not None:
        ctrl.update(
            teacher_sha256=teacher_model()["sha256"],
            teacher_cycles=teacher.cycles,
            teacher_s=teacher.optimization_wall_s,
        )
    row = dict(
        result,
        method=method,
        case_id=case["case_id"],
        stratum=case["case_id"][-1],
        scenario_id=case["scenario_id"],
        controller=ctrl,
    )
    return json_value(
        dict(
            row=row,
            steps=env.log,
            plans=plans,
            labels=labels,
            start_index=int(sim.start),
            requests=actor.decision_log,
            execution=env.execution_log,
            certified_cl_values=[float(x) for x in sim.cl_actions],
        )
    )


def _check_requests(d, morph):
    levels = CFG["actions"]["morph_levels"] if morph else [0.0]
    deltas = CFG["actions"]["cl_levels"]
    check(len(d["requests"]) == (len(d["steps"]) + 3) // 4, "decision count")
    for j, req in enumerate(d["requests"]):
        plan = d["plans"][j // 4][1]
        capped = _plan(req["capped"], morph)
        check(
            req["t"] == 12 * j
            and req["cycle"] == j // 4 + 1
            and req["morph"] is morph
            and req["retained"] == plan
            and capped[3:].tolist() == plan[3:]
            and audit.number(req["continuous_cl"])
            and req["continuous_w"] == plan[3 + pc.phase(12 * j, pc.SPEC["phases"])],
            "decision mismatch",
        )
        a = req["action"]
        check(
            type(a) is int
            and 0 <= a < len(deltas) * len(levels)
            and req["delta_cl"] == deltas[a // len(levels)]
            and req["requested_w"] == levels[a % len(levels)],
            "action mismatch",
        )


def _check_steps(d, morph, sim):
    r = d["row"]
    s = r["evidence_stats"]
    table = d["certified_cl_values"]
    steps = d["steps"]
    check(
        steps
        and len(steps) == len(d["execution"]) == s["attempted_steps"]
        and d["start_index"] == sim.start
        and table == [float(x) for x in sim.cl_actions],
        "trace length, action table or start index",
    )
    channels = Counter()
    switches = 0
    for j, (x, e) in enumerate(zip(steps, d["execution"])):
        last = j + 1 == len(steps)
        check(
            len(x) == 13
            and all(audit.number(v) for v in x[:-1])
            and x[0] == e["t"] == 3 * j
            and x[1] == e["end"] == min(3 * (j + 1), r["t_end"])
            and x[6] == e["cl_target"]
            and x[7] == e["requested_w"] == d["requests"][j // 4]["requested_w"]
            and x[8:11] == [e["source"], e["target"], e["switches"]]
            and x[-1] == e["reason"] == (r["reason"] if last else None),
            "trace mismatch",
        )
        check(
            all(type(i) is int and 0 <= i < len(sim.db.ids) for i in x[8:10])
            and type(x[10]) is int
            and x[10] - switches in (0, 1),
            "invalid geometry history",
        )
        if not morph:
            check(x[7] == x[10] == 0 and x[8] == x[9] == sim.start, "physical lock violated")
        index = e["certified_index"]
        check(e["committed"] is (j < s["committed_steps"]), "commit count")
        if e["committed"]:
            check(
                e["end"] == e["t"] + 3
                and type(index) is int
                and 0 <= index < len(table)
                and e["certified_cl"] == table[index]
                and e["channel"],
                "bad commit receipt",
            )
            channels[e["channel"]] += 1
        else:
            check(
                last
                and e["end"] == e["t"]
                and index is None
                and e["certified_cl"] is None
                and e["channel"] is None
                and x[10] == switches,
                "spurious execution",
            )
        switches = x[10]
    x = steps[-1]
    check(
        x[2] == r["h_end"]
        and x[3] == r["V_end"]
        and x[11] == r["min_margin"]
        and x[1] == r["t_end"]
        and switches == r["n_switches"]
        and dict(channels) == r["channels"],
        "terminal mismatch",
    )


def validate_record(d, case, method, actor_hash, morph):
    r = d["row"]
    a = r["controller"]
    check(
        type(morph) is bool
        and method in (LABEL, NET)
        and (method == LABEL or actor_hash)
        and r["case_id"] == case["case_id"]
        and r["method"] == a["kind"] == method
        and a["geometry"] == (None if morph else LOCK)
        and a["morph"] is morph
        and a.get("policy_sha256") == actor_hash
        and a["certifier_q_margin"] == Q,
        "case or actor mismatch",
    )
    audit.check_row(r, case, CFG, *audit.validate_paired_config(CFG))
    check(len(d["plans"]) == a["cycles"] == (len(d["steps"]) + 15) // 16, "plan count")
    for j, (t, u) in enumerate(d["plans"]):
        check(t == 48 * j, "bad clock")
        _plan(u, morph)
    _check_requests(d, morph)
    _check_steps(d, morph, runtime())
    check(len(d["labels"]) == (a["cycles"] if method == LABEL else 0), "missing teacher visits")
    if method == LABEL:
        check(
            a["teacher_sha256"] == teacher_model()["sha256"] and a["teacher_cycles"] == a["cycles"],
            "wrong teacher",
        )
    for j, (obs, raw, target, st, detail) in enumerate(d["labels"]):
        prev = pc.U0.tolist() if j == 0 else d["plans"][j - 1][1]
        w = 0.0 if j == 0 else d["steps"][16 * j - 1][7]
        check(
            len(obs) == pc.OBS_DIM
            and all(audit.number(v) for v in obs)
            and obs[-6:] == prev
            and obs[15] == obs[22] == w,
            "previous plan or morph input changed",
        )
        check(actor_hash is not None or raw == d["plans"][j][1], "teacher plan mismatch")
        pc.validate_label_record(
            np.array(obs), _plan(raw, morph), _plan(target, morph), st, detail, initial=(j == 0)
        )
    return r
