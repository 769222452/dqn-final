"""The pinned paired actors' fly and validate_record functions with a separate,
explicitly no-oracle runtime contract. All policy and evidence checks are unchanged."""
import time
import numpy as np
from target_rl import config
from target_rl.chain import core
from target_rl.plan_evidence import flight_result, json_value
from target_rl.v4r import paired_evidence as audit, policy_control as pc
from experiments.v4r.paired_admission_20261216.actors import (
    Student, Teacher, Flight, _visit, _plan, _check_requests, _check_steps,
    LABEL, NET, Q, LOCK, teacher_model, check)
CFG = config.load()

def runtime():
    env = core(False)["env"]
    check(config.load()==CFG and CFG["chain"]["true_ocp_fallback"] is False
          and env.oracle_enabled is False and env.lookahead_guard is None
          and env.db.ids[env.start]==LOCK and env.post_corrector is not None
          and env.ood_physics_fallback and len(set(env.db.candidates))==2091
          and env.transition.duration==8 and env.cfg["ocp"]["audit_dt_s"]==.1
          and env.controller.metadata["model_sha256"]=="32c12209aae5e9a870227048fee30945c4e0ceccaffe4372921d61b9ccdb569b",
          "center17 runtime mismatch")
    return env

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
