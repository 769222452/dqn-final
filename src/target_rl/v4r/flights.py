"""Actual certified flights and one-prefix/many-suffix state extraction."""

from __future__ import annotations

import time

from target_rl.joint_plan import JointController
from target_rl.plan_evidence import (RecordedChainFlight, close_evidence,
                                     flight_result, snapshot_flight)
from target_rl.plan_identity import content_hash
from target_rl.scenario import Scenario, Target

from .actions import action_manifest, execute_macro
from .observation import observe
from .rollout import ParentPolicy, run_from_snapshot
from .validation import validate_outcome


def new_flight(case, morph, evidence_path=None, metadata=None):
    return RecordedChainFlight(Scenario(**case['scenario']), Target(**case['target']),
                               bool(morph), evidence_path=evidence_path, metadata=metadata)


def full_policy_flight(case, parent: ParentPolicy, cfg, evidence_path=None):
    env = new_flight(case, parent.manifest['morph'])
    start = snapshot_flight(env, include_evidence=False)
    return run_from_snapshot(start, parent, cfg, evidence_path=evidence_path,
                             metadata=dict(case=case['case_id'], parent=parent.identity))


def prefix_snapshots(case, parent: ParentPolicy, cfg, selected_times, store, *, stop=None):
    """One full parent flight, saving exact dynamic checkpoints at fixed macro boundaries."""
    period = float(cfg['macro']['duration_s'])
    selected = {float(t) for t in selected_times}
    if any(t < 0 or t >= float(cfg['mission']['duration_s']) or
           abs(t / period - round(t / period)) > 1e-9 for t in selected):
        raise ValueError('Requested snapshot is not a legal macro boundary')
    key = dict(case=case['case_id'], parent=parent.identity, times=sorted(selected))
    dep = content_hash(key)
    cached = store.store.read_result('prefixes', key, dep)
    if cached is not None:
        validate_outcome(cached['outcome'], context=f'cached prefix {case["case_id"]}', cfg=cfg)
        for t in cached['reached_times']:
            store.read_snapshot(case, t, parent)
        return cached
    if stop is not None and stop():
        raise InterruptedError('V4R prefix stopped before certified flight')
    env = new_flight(case, parent.manifest['morph'])
    if env.phys:
        raise ValueError('Prefix extraction must run on the certified surrogate/OCP chain')
    actions = action_manifest(cfg, parent.manifest['morph'])
    reached = []
    start = time.perf_counter()
    while not env.done:
        if stop is not None and stop():
            raise InterruptedError('V4R prefix stopped at a macro boundary')
        if env.t in selected:
            store.save_snapshot(case, parent, env)
            reached.append(float(env.t))
        option = actions[parent.choose(observe(env))]
        execute_macro(env, option, cfg)
    outcome = flight_result(env, time.perf_counter() - start)
    validate_outcome(outcome, context=f'prefix {case["case_id"]}', cfg=cfg)
    close_evidence(env)
    for t in sorted(selected - set(reached)):
        store.unreachable(case, t, parent, dict(prefix_t_end=env.t,
                                                prefix_reason=env.reason,
                                                prefix_failure=outcome['failure_category']))
    row = dict(schema='v4r-prefix/1', key=key, reached_times=reached,
               unreachable_times=sorted(selected-set(reached)), outcome=outcome)
    store.store.write_result('prefixes', key, row, dep)
    return row


def pc_flight(case, morph: bool, cfg, evidence_path=None):
    """Q12's three-phase strong PC in the same recorded execution chain."""
    kind = 'legacy_pc' if morph else 'legacy_pc_fixed'
    env = new_flight(case, morph, evidence_path,
                     dict(method='strong_pc_morph' if morph else 'strong_pc_fixed',
                          case=case['case_id']))
    controller = JointController(dict(id='v4r_pc', kind=kind, phases=[400., 800.]), env)
    decisions = []
    started = time.perf_counter()
    while not env.done:
        t0 = float(env.t)
        action = controller.action(env)
        env.step(action)
        decisions.append(dict(t=t0, low_action=int(action), t_end=float(env.t),
                              requested_w=float(env.w_cur), reason=env.reason))
    outcome = flight_result(env, time.perf_counter() - started)
    close_evidence(env)
    return dict(result=outcome, decisions=decisions,
                controller=dict(kind=kind, cycles=controller.cycles,
                                predictions=controller.n_predictions,
                                optimization_wall_s=controller.optimization_wall_s))
