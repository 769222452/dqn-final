"""Same-state certified suffixes for screening recovery proposals.

The baseline follows the frozen parent network. A candidate replaces only one
48 s high-level plan and then resumes that same network on the state reached
by the candidate. Both branches execute the original 3 s certified chain.
"""

from __future__ import annotations

import time
import traceback
import numpy as np

from target_rl import config
from target_rl.plan_evidence import close_evidence, flight_result, restore_flight, snapshot_flight
from target_rl.plan_identity import content_hash, snapshot_hash
from target_rl.joint_plan import phase

from .flights import new_flight
from .policy_control import CYCLE, PolicyController, U0, verify_policy
from .validation import validate_outcome


SCHEMA = 'v4r-recovery-branch/1'


def capture_branch(env, controller, experiment_id):
    """Capture full hidden plant state separately from the selector's memory."""
    if env.done or abs(env.t/CYCLE-round(env.t/CYCLE)) > 1e-8:
        raise ValueError('Branch must start before a complete high-level decision')
    if controller.u is None and env.t != 0.:
        raise ValueError('Missing prior plan at a later decision')
    if controller.u is not None and env.t < controller.next_cycle-1e-8:
        raise ValueError('Controller is not due to replan')
    if not experiment_id:
        raise ValueError('A separate recovery experiment identity is required')
    state = dict(schema=SCHEMA, experiment_id=str(experiment_id),
                 config_sha256=content_hash(config.load()),
                 policy_sha256=controller.policy['sha256'],
                 flight=snapshot_flight(env, include_evidence=False),
                 controller=dict(u=None if controller.u is None else controller.u.tolist(),
                                 next_cycle=float(controller.next_cycle),
                                 cycles=int(controller.cycles)))
    state['snapshot_hash'] = snapshot_hash(state['flight'])
    state['id'] = content_hash(state)
    return state


def verify_branch(state, policy, experiment_id):
    if state.get('schema') != SCHEMA or state.get('experiment_id') != experiment_id:
        raise ValueError('Recovery experiment identity mismatch')
    if state.get('policy_sha256') != verify_policy(policy)['sha256']:
        raise ValueError('Frozen parent policy mismatch')
    if state.get('config_sha256') != content_hash(config.load()):
        raise ValueError('Resolved configuration changed since branch capture')
    if state.get('snapshot_hash') != snapshot_hash(state['flight']):
        raise ValueError('Complete flight snapshot changed')
    body = {k: v for k, v in state.items() if k != 'id'}
    if state.get('id') != content_hash(body):
        raise ValueError('Recovery branch record changed')
    t = float(state['flight']['attributes']['t'])
    if abs(t/CYCLE-round(t/CYCLE)) > 1e-8 or state['flight']['attributes']['done']:
        raise ValueError('Invalid branch time or terminal state')
    return state


def candidate_in_deployed_box(state, policy, candidate):
    """Check the whole six-dimensional plan without silently clipping it."""
    plan = np.asarray(candidate, float)
    if plan.shape != (6,) or not np.isfinite(plan).all():
        raise ValueError('Candidate needs six finite plan parameters')
    lo, hi = (np.asarray(p, float) for p in policy['bounds'])
    if np.any(plan < lo-1e-12) or np.any(plan > hi+1e-12):
        raise ValueError('Candidate exceeds frozen parameter bounds')
    previous = state['controller']['u']
    if previous is not None:
        previous = np.asarray(previous, float)
        delta = np.asarray(policy['delta'], float)
        if np.any(np.abs(plan-previous) > delta+1e-12):
            raise ValueError('Candidate cannot be emitted by the frozen correction head')
        k = phase(float(state['flight']['attributes']['t']), policy['phases'])
        if not np.array_equal(plan[:k], previous[:k]) or not np.array_equal(
                plan[3:3+k], previous[3:3+k]):
            raise ValueError('Candidate changed an already completed plan phase')
    return plan


def run_suffix(state, policy, experiment_id, *, candidate=None, evidence_path=None):
    """Complete certified flight from an exact state, with one optional override."""
    verify_branch(state, policy, experiment_id)
    proposal = None if candidate is None else candidate_in_deployed_box(state, policy, candidate)
    env = restore_flight(state['flight'], evidence_path, dict(experiment_id=experiment_id,
                         parent_policy_sha256=policy['sha256'],
                         snapshot_hash=state['snapshot_hash'], branch='baseline' if proposal is None else 'candidate'))
    try:
        if env.phys or not env.morph:
            raise ValueError('Recovery branch must use the certified morphing chain')
        controller = PolicyController(env, policy)
        memory = state['controller']
        controller.u = None if memory['u'] is None else np.asarray(memory['u'], float).copy()
        controller.next_cycle = float(memory['next_cycle'])
        controller.cycles = int(memory['cycles'])
        if proposal is not None:
            controller.u = proposal.copy()
            controller.next_cycle = float(env.t)+CYCLE
            controller.cycles += 1
        start = time.perf_counter()
        plans, decisions = [], []
        while not env.done:
            t0 = float(env.t)
            before_cycles = controller.cycles
            action = controller.action(env)
            if controller.cycles != before_cycles or t0 == state['flight']['attributes']['t']:
                plans.append(dict(t=t0, parameters=controller.u.tolist(),
                                  source='candidate_once' if proposal is not None and len(plans) == 0 else 'frozen_parent'))
            env.step(action)
            decisions.append(dict(t=t0, low_action=int(action), t_end=float(env.t),
                                  requested_w=float(env.w_cur), reason=env.reason))
        result = flight_result(env, time.perf_counter()-start)
        result['evidence_stats_scope'] = 'suffix_only'
        result['wall_s_scope'] = 'suffix_only'
        validate_outcome(result, context='V4R recovery certified suffix')
        close_evidence(env)
    except Exception as exc:
        _close_failed_evidence(env, exc)
        raise
    answer = dict(result=result, plans=plans, decisions=decisions,
                  experiment_id=experiment_id, state_id=state['id'],
                  policy_sha256=policy['sha256'], snapshot_hash=state['snapshot_hash'],
                  candidate=None if proposal is None else proposal.tolist())
    answer['id'] = content_hash(answer)
    return answer


def paired_suffix(state, policy, experiment_id, candidate, *, baseline=None,
                  evidence_path=None):
    """Compare one candidate with the same-state parent on complete task return."""
    verify_branch(state, policy, experiment_id)
    candidate_in_deployed_box(state, policy, candidate)
    baseline = baseline if baseline is not None else run_suffix(state, policy, experiment_id)
    if baseline.get('id') != content_hash({k:v for k,v in baseline.items() if k != 'id'}) or \
            baseline.get('experiment_id') != experiment_id or \
            baseline.get('state_id') != state['id'] or \
            baseline.get('policy_sha256') != policy['sha256'] or \
            baseline.get('snapshot_hash') != state['snapshot_hash'] or baseline.get('candidate') is not None:
        raise ValueError('Cached baseline has a different parent or complete state')
    validate_outcome(baseline['result'], context='V4R recovery paired baseline')
    trial = run_suffix(state, policy, experiment_id, candidate=candidate,
                       evidence_path=evidence_path)
    base, new = baseline['result'], trial['result']
    if baseline['plans'][0]['parameters'] == trial['plans'][0]['parameters']:
        for key in ('G', 'hit', 't_end', 'range_km', 'V_end', 'reason',
                    'failure_category', 'n_switches'):
            if base[key] != new[key]:
                raise RuntimeError('Same first plan changed certified result: ' + key)
    answer = dict(schema='v4r-recovery-pair/1', experiment_id=experiment_id,
                state_id=state['id'], snapshot_hash=state['snapshot_hash'],
                parent_policy_sha256=policy['sha256'],
                candidate_plan=np.asarray(candidate, float).tolist(),
                baseline=base, candidate=new, advantage=float(new['G']-base['G']),
                rescued=bool(new['hit'] and not base['hit']),
                lost=bool(base['hit'] and not new['hit']),
                trial=trial)
    answer['id'] = content_hash(answer)
    return answer


def screen_nominal_recovery(state, policy, experiment_id):
    """Read current observations and propose local plans without truth rollouts."""
    from .recovery import RecoveryLearnedDragController, nominal_recovery_search

    verify_branch(state, policy, experiment_id)
    env = restore_flight(state['flight'])
    teacher = RecoveryLearnedDragController(env, policy['drag_model'],
                certifier_q_margin=policy.get('certifier_q_margin'))
    prior = state['controller']['u']
    prior = U0.copy() if prior is None else np.asarray(prior, float).copy()
    teacher.u = teacher.legacy.u = prior.copy()
    teacher.prepare(env, label_diagnostics=True)
    diagnostic = teacher.last_label_diagnostic
    search = diagnostic.get('recovery')
    if search is None:
        # Successful controls are screened too, so their certified branches can
        # measure losses. These are proposals, not labels or deployment actions.
        search = nominal_recovery_search(teacher._predict, env, prior,
                                         phases=teacher.phases)
    feasible = sorted((row for row in search['tested'] if 'terminal_score' in row),
                      key=lambda row: (row['terminal_score'], row['name']))
    result = dict(schema='v4r-nominal-recovery-screen/1',
                  experiment_id=experiment_id, state_id=state['id'],
                  snapshot_hash=state['snapshot_hash'],
                  parent_policy_sha256=policy['sha256'],
                  base_plan=prior.tolist(), diagnostic=diagnostic,
                  candidate_plan=feasible[0]['plan'] if feasible else None,
                  candidate_plans=[row['plan'] for row in feasible[:6]],
                  screening=search,
                  certified=False)
    result['id'] = content_hash(result)
    return result


def collect_parent_snapshots(case, policy, experiment_id, times, *, evidence_path=None):
    """One parent flight, returning exact states at requested 48 s boundaries."""
    times = tuple(sorted(set(map(float, times))))
    if any(t < 0 or t >= 1200 or abs(t/CYCLE-round(t/CYCLE)) > 1e-8 for t in times):
        raise ValueError('Requested snapshot time is not a legal decision boundary')
    env = new_flight(case, True, evidence_path,
                     dict(experiment_id=experiment_id, case_id=case['case_id'],
                          policy_sha256=policy['sha256'], branch='parent'))
    try:
        controller = PolicyController(env, policy)
        snapshots = {}
        start = time.perf_counter()
        while not env.done:
            if env.t in times:
                snapshots[str(int(env.t))] = capture_branch(env, controller, experiment_id)
            env.step(controller.action(env))
        result = flight_result(env, time.perf_counter()-start)
        validate_outcome(result, context='V4R recovery parent flight')
        close_evidence(env)
    except Exception as exc:
        _close_failed_evidence(env, exc)
        raise
    return dict(case_id=case['case_id'], parent=result,
                requested_times=list(times), reached_times=sorted(map(int, snapshots)),
                snapshots=snapshots)


def _close_failed_evidence(env, exc):
    """Seal a partial gzip log as an engineering failure, never as task return."""
    writer = getattr(env, '_evidence', None)
    if writer is not None and not writer.closed:
        writer.close(dict(engineering_failure=dict(type=type(exc).__name__,
                           message=str(exc), traceback=traceback.format_exc())))
        env._evidence = None
