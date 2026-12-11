"""DAgger-style supervised plan imitation using a physics-and-data planner as teacher.

The world model fuses the certified chain's nominal physics with the drag residual
learned from flight data (drag_residual.LearnedDrag). Policy improvement happens
inside that fused model: the learned-drag planner optimizes the six plan parameters
at every visited state, and the policy network distills the improved plans. The
network then flies on its own and the planner relabels the states it actually
reaches (DAgger-style expert iteration), closing the collect-improve-distill loop.
In flight only the network runs, one forward pass per 48 s cycle; every action
still goes through the unchanged certified execution chain and its audits.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import time

import numpy as np

from target_rl import config
from target_rl.joint_plan import CYCLE, action_to_target, phase, planned_target
from .drag_residual import LearnedDrag, LearnedDragController, SPEC, cap_q_ratio

SCHEMA = 'v4r-mbrl-policy/2'
STATUS_SCHEMA = 'v4r-mbrl-policy/3'
LABEL_STATUSES = frozenset(('ACCEPTED_IMPROVEMENT', 'FEASIBLE_HOLD',
                            'FAILED_HOLD', 'NOMINAL_CANDIDATE_ONLY'))
TRAINABLE_LABEL_STATUSES = frozenset(('ACCEPTED_IMPROVEMENT', 'FEASIBLE_HOLD'))
HIDDEN = 48
TRAIN = dict(steps=20000, lr=1e-3, batch=256, eval_every=250, patience=16, l2=1e-5)
# The planner plans once (four Newton iterations) and then only corrects: the first-cycle plan
# is a large scenario-dependent jump, later corrections are small (95th percentile well inside
# the box below). The policy mirrors that structure: an absolute plan head for the first cycle
# and a correction head whose output box hard-limits the noise it can inject per cycle.
DELTA = np.array([.08, .08, .3, .1, .25, .3])


def bounds(cfg=None):
    """Planner parameter box: three dynamic-pressure ratios, then three morph levels."""
    rb = (cfg or config.load())['predictor_corrector']['r_bounds']
    return np.array([rb[0]]*3+[0.]*3, float), np.array([rb[1]]*3+[1.]*3, float)


U0 = np.array([.8, .8, .8, 0., 0., 0.])  # the planner's own initial plan (baselines.PredictorCorrector)


def observe(env, learned, prev_u):
    """Normalized policy input: the flight's own observation, phase, morph, fused-model scale
    and the plan currently being flown (the planner itself corrects incrementally, so the
    distilled policy needs the previous plan to reproduce that structure)."""
    k = phase(env.t, SPEC['phases'])
    one_hot = [1. if k == j else 0. for j in range(3)]
    k_hat = float(np.clip(learned.scale(env), *learned.bounds))
    return np.asarray(list(env.features(True))+one_hot+[float(env.w_cur), k_hat-1.]
                      + list(np.asarray(prev_u, float)), float)


# 19 onboard features (RecordedChainFlight.features(True): state, target errors, estimator
# values, coarse onboard prediction) + 3 phase one-hot + w_cur + fused-model scale + 6 prev plan.
OBS_DIM = 30


# ---------------------------------------------------------------------------------------------- network
def init(rng, sizes):
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        params += [rng.normal(0., 1./math.sqrt(a), (a, b)), np.zeros(b)]
    return params


def forward(params, X):
    acts = [X]
    h = X
    n = len(params)//2
    for k in range(n):
        h = h@params[2*k]+params[2*k+1]
        if k < n-1:
            h = np.tanh(h)
        acts.append(h)
    return h, acts


def backward(params, acts, dout):
    grads = [None]*len(params)
    g = np.asarray(dout, float)
    n = len(params)//2
    for k in reversed(range(n)):
        grads[2*k] = acts[k].T@g
        grads[2*k+1] = g.sum(axis=0)
        if k > 0:
            g = (g@params[2*k].T)*(1.-acts[k]**2)
    return grads


def squash(z, lo, hi):
    return lo+(hi-lo)/(1.+np.exp(-z))


# ---------------------------------------------------------------------------------------------- training
def _train_head(X, Y, vX, vY, hidden, seed, cfg):
    """One squashed-output regression head; Y and vY are already in [0, 1]."""
    rng = np.random.default_rng(seed)
    sizes = (X.shape[1], hidden, hidden, Y.shape[1])
    params = init(rng, sizes)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = .9, .999, 1e-8
    best, best_params, bad, history = np.inf, [p.copy() for p in params], 0, []
    for step in range(1, cfg['steps']+1):
        idx = rng.integers(0, len(X), min(cfg['batch'], len(X)))
        z, acts = forward(params, X[idx])
        s = 1./(1.+np.exp(-z))
        r = s-Y[idx]
        grads = backward(params, acts, 2.*r*s*(1.-s)/r.size)
        for j, (p, g) in enumerate(zip(params, grads)):
            g = g+cfg['l2']*p
            m[j] = b1*m[j]+(1-b1)*g
            v[j] = b2*v[j]+(1-b2)*g*g
            p -= cfg['lr']*(m[j]/(1-b1**step))/(np.sqrt(v[j]/(1-b2**step))+eps)
        if step % cfg['eval_every'] == 0:
            vz = forward(params, vX)[0]
            score = float(np.mean((1./(1.+np.exp(-vz))-vY)**2))
            history.append([step, score])
            if score < best-1e-7:
                best, best_params, bad = score, [p.copy() for p in params], 0
            else:
                bad += 1
                if bad >= cfg['patience']:
                    break
    def rmse(X_, Y_):
        s_ = 1./(1.+np.exp(-forward(best_params, X_)[0]))
        return np.sqrt(np.mean((s_-Y_)**2, axis=0)).tolist()
    return best_params, dict(sizes=list(sizes), history=history, train_rmse=rmse(X, Y),
                             holdout_rmse=rmse(vX, vY))


def fit_policy(samples, drag_model, certifier_q_margin=None, hidden=HIDDEN, seed=20261208,
               holdout_frac=.25, cfg=TRAIN, fit_identity=None, scenario_groups=None,
               label_statuses=None):
    """samples: list of (case_id, obs array [n,OBS_DIM], plans array [n,6]) per flight.

    Distills the planner into two heads, holdout by whole disturbance scenario:
    the plan head regresses the first-cycle absolute plan in the parameter box,
    the correction head regresses every later cycle's plan change in the DELTA box.
    """
    from target_rl.plan_identity import content_hash
    if len(samples) < 8:
        raise ValueError('Too few policy-fit flights')
    if any(s[1].shape[1] != OBS_DIM or len(s[1]) < 2 for s in samples):
        raise ValueError('Plan data has a different observation layout')
    names = [c for c, _, _ in samples]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate policy-fit flight')
    if label_statuses is not None:
        if len(label_statuses) != len(samples):
            raise ValueError('Label status arrays do not match policy-fit flights')
        label_statuses = [np.asarray(status) for status in label_statuses]
        for (_, obs, _), status in zip(samples, label_statuses):
            if status.shape != (len(obs),) or status.dtype.kind not in 'US' or \
                    not set(status.tolist()) <= LABEL_STATUSES:
                raise ValueError('Unknown or misaligned teacher label status')
    lo, hi = bounds()
    if scenario_groups is not None and len(scenario_groups) != len(samples):
        raise ValueError('Scenario groups do not match policy-fit flights')
    scen = np.array(scenario_groups if scenario_groups is not None else
                    [c.rsplit('_', 1)[0] for c in names])
    uniq = np.unique(scen)
    rng = np.random.default_rng(seed)
    hold = set(rng.choice(uniq, int(round(len(uniq)*holdout_frac)), replace=False).tolist())
    tr = [i for i in range(len(samples)) if scen[i] not in hold]
    te = [i for i in range(len(samples)) if scen[i] in hold]
    X = np.concatenate([samples[i][1] if label_statuses is None else
                        samples[i][1][np.isin(label_statuses[i], list(TRAINABLE_LABEL_STATUSES))]
                        for i in tr])
    if len(X) == 0:
        raise ValueError('No trainable teacher labels in the training fold')
    mean, std = X.mean(axis=0), X.std(axis=0)+1e-8

    def split(indices, head):
        Xs, Ys = [], []
        for i in indices:
            obs, plans = samples[i][1], samples[i][2]
            if head == 0:
                keep = np.ones(1, bool) if label_statuses is None else \
                    np.isin(label_statuses[i][:1], list(TRAINABLE_LABEL_STATUSES))
                Xs.append(obs[:1][keep])
                Ys.append(((plans[:1]-lo)/(hi-lo))[keep])
            else:
                delta = np.clip(plans[1:]-obs[1:, -6:], -DELTA, DELTA)
                keep = np.ones(len(delta), bool) if label_statuses is None else \
                    np.isin(label_statuses[i][1:], list(TRAINABLE_LABEL_STATUSES))
                Xs.append(obs[1:][keep])
                Ys.append(((delta+DELTA)/(2.*DELTA))[keep])
        x, y = np.concatenate(Xs), np.concatenate(Ys)
        if not len(x):
            raise ValueError('No trainable teacher labels for policy head %d in this fold' % head)
        return (x-mean)/std, y

    heads, diags = [], []
    for head in (0, 1):
        p, d = _train_head(*split(tr, head), *split(te, head), hidden, seed+head, cfg)
        heads.append([w.tolist() for w in p])
        diags.append(d)
    out = dict(schema=STATUS_SCHEMA if label_statuses is not None else SCHEMA,
               hidden=hidden, seed=seed, plan_head=heads[0], correction_head=heads[1],
               plan_diagnostics=diags[0], correction_diagnostics=diags[1],
               obs_mean=mean.tolist(), obs_std=std.tolist(), bounds=[lo.tolist(), hi.tolist()],
               delta=DELTA.tolist(), phases=list(SPEC['phases']), cycle_s=float(CYCLE),
               certifier_q_margin=certifier_q_margin, training=dict(cfg),
               n_flights=len(samples), n_plans=int(sum(len(s[2]) for s in samples)),
               holdout_scenarios=sorted(hold), fit_cases=sorted(names), fit_identity=fit_identity,
               drag_model=deepcopy(drag_model))
    if label_statuses is not None:
        from collections import Counter
        counts = dict(sorted(Counter(str(s) for status in label_statuses for s in status).items()))
        out['label_training'] = dict(schema='v4r-teacher-label-status/1', raw_status_counts=counts,
                                     excluded_statuses=sorted(LABEL_STATUSES-TRAINABLE_LABEL_STATUSES),
                                     train_plan_labels=len(split(tr, 0)[0]),
                                     train_correction_labels=len(split(tr, 1)[0]),
                                     holdout_plan_labels=len(split(te, 0)[0]),
                                     holdout_correction_labels=len(split(te, 1)[0]))
    out['sha256'] = content_hash(out)
    return out


def verify_policy(policy):
    from target_rl.plan_identity import content_hash
    from .drag_residual import verify_model
    if policy.get('schema') not in (SCHEMA, STATUS_SCHEMA) or policy.get('sha256') != content_hash(
            {k: v for k, v in policy.items() if k != 'sha256'}):
        raise ValueError('Policy identity mismatch')
    if policy['schema'] == STATUS_SCHEMA:
        label = policy.get('label_training')
        if not isinstance(label, dict) or label.get('schema') != 'v4r-teacher-label-status/1' or \
                label.get('excluded_statuses') != sorted(LABEL_STATUSES-TRAINABLE_LABEL_STATUSES):
            raise ValueError('Policy label-status training identity mismatch')
    for head in ('plan_head', 'correction_head'):
        for p in policy[head]:
            if not np.isfinite(np.asarray(p, float)).all():
                raise ValueError('Nonfinite policy weights')
    verify_model(policy['drag_model'])
    return policy


# ---------------------------------------------------------------------------------------------- flight
class PolicyController:
    """One forward pass per cycle; no optimization at flight time."""

    def __init__(self, env, policy):
        self.policy = verify_policy(deepcopy(policy))
        self.learned = LearnedDrag(self.policy['drag_model'])
        self.heads = [[np.asarray(p, float) for p in self.policy[h]]
                      for h in ('plan_head', 'correction_head')]
        self.mean = np.asarray(self.policy['obs_mean'], float)
        self.std = np.asarray(self.policy['obs_std'], float)
        self.lo, self.hi = (np.asarray(b, float) for b in self.policy['bounds'])
        self.delta = np.asarray(self.policy['delta'], float)
        self.phases = [float(p) for p in self.policy['phases']]
        self.q_margin = self.policy.get('certifier_q_margin')
        self.next_cycle = 0.
        self.cycles = 0
        self.inference_wall_s = 0.
        self.u = None

    def plan(self, env):
        prev = U0 if self.u is None else self.u
        obs = ((observe(env, self.learned, prev)-self.mean)/self.std)[None, :]
        if self.u is None:
            return squash(forward(self.heads[0], obs)[0][0], self.lo, self.hi)
        correction = squash(forward(self.heads[1], obs)[0][0], -self.delta, self.delta)
        return np.clip(prev+correction, self.lo, self.hi)

    def action(self, env):
        if self.u is None or env.t >= self.next_cycle-1e-9:
            tick = time.perf_counter()
            self.u = self.plan(env)
            self.inference_wall_s += time.perf_counter()-tick
            self.next_cycle = env.t+CYCLE
            self.cycles += 1
        flown = cap_q_ratio(self.u, len(self.phases)+1, env.k_rho(), self.q_margin)
        cl, wl = planned_target(env, flown, self.phases, 'r')
        return action_to_target(env, cl, wl)


def policy_flight(case, cfg, policy, evidence_path=None):
    """Same recorded execution chain and loop as flights.pc_flight, with the learned policy."""
    from target_rl.plan_evidence import close_evidence, flight_result
    from .flights import new_flight
    env = new_flight(case, True, evidence_path,
                     dict(method='mbrl_policy_morph', case=case['case_id'], policy_sha256=policy['sha256']))
    controller = PolicyController(env, policy)
    decisions = []
    started = time.perf_counter()
    while not env.done:
        t0 = float(env.t)
        action = controller.action(env)
        env.step(action)
        decisions.append(dict(t=t0, low_action=int(action), t_end=float(env.t),
                              requested_w=float(env.w_cur), reason=env.reason))
    outcome = flight_result(env, time.perf_counter()-started)
    close_evidence(env)
    return dict(result=outcome, decisions=decisions,
                controller=dict(kind='mbrl_policy', cycles=controller.cycles,
                                inference_wall_s=controller.inference_wall_s,
                                policy_sha256=policy['sha256'],
                                certifier_q_margin=controller.q_margin))


# ---------------------------------------------------------------------------------------------- data
def _label_trace_json(detail):
    """Encode every diagnostic, including failures with nonfinite prediction margins.

    A nominal trajectory can stop before computing a margin. JSON has no
    nonfinite numbers, so keep its location explicitly while storing null at
    that location. This affects evidence serialization only, not the planner.
    """
    nonfinite = []

    def safe(value, path):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, dict):
            return {str(k): safe(v, f'{path}.{k}' if path else str(k)) for k, v in value.items()}
        if isinstance(value, (tuple, list, np.ndarray)):
            return [safe(v, f'{path}[{i}]') for i, v in enumerate(value)]
        if isinstance(value, float) and not math.isfinite(value):
            nonfinite.append(path)
            return None
        return value

    encoded = safe(detail, '')
    if nonfinite:
        encoded['nonfinite_fields'] = nonfinite
    return json.dumps(encoded, allow_nan=False, sort_keys=True)


def collect_flight(case, cfg, drag_model, certifier_q_margin=None, policy=None,
                   label_diagnostics=False, recovery_teacher=False):
    """One certified flight labeling every visited cycle state with the planner's improved plan.

    Without a policy the planner also flies (round-0 distillation data); with one
    the policy flies and the planner only relabels the states the policy reaches.
    """
    from target_rl.plan_evidence import close_evidence, flight_result
    from .flights import new_flight
    if recovery_teacher and policy is None:
        raise ValueError('Nominal recovery teacher cannot act before certified paired validation')
    who = 'planner' if policy is None else 'policy'
    env = new_flight(case, True, None, dict(method='mbrl_collect_'+who, case=case['case_id']))
    label_diagnostics = bool(label_diagnostics or recovery_teacher)
    teacher_class = LearnedDragController
    if recovery_teacher:
        from .recovery import RecoveryLearnedDragController
        teacher_class = RecoveryLearnedDragController
    teacher = teacher_class(env, drag_model, certifier_q_margin=certifier_q_margin)
    actor = teacher if policy is None else PolicyController(env, policy)
    obs_rows, plan_rows, gap = [], [], []
    label_details = [] if label_diagnostics else None
    started = time.perf_counter()
    while not env.done:
        if env.t >= teacher.next_cycle-1e-9:
            # The flown plan up to now: the teacher's own previous plan in round 0,
            # the policy's previous output when the policy flies.
            prev = np.asarray(teacher.u, float).copy() if policy is None else \
                (U0 if actor.u is None else np.asarray(actor.u, float).copy())
            obs = observe(env, teacher.learned, prev)
            if policy is not None:
                # Relabel from the plan actually held by the student. The legacy
                # optimizer warm-starts from legacy.u, so synchronize both copies.
                teacher.u = prev.copy()
                teacher.legacy.u = prev.copy()
            if label_diagnostics:
                teacher.prepare(env, label_diagnostics=True)
                detail = deepcopy(teacher.last_label_diagnostic)
                if detail.get('status') not in LABEL_STATUSES:
                    raise ValueError('Teacher did not record an explicit label status')
                raw_delta = np.asarray(teacher.u, float)-prev
                detail['raw_delta'] = raw_delta.tolist()
                detail['executable_delta'] = (np.clip(raw_delta, -DELTA, DELTA).tolist()
                                               if len(obs_rows) else None)
                detail['label_role'] = 'absolute_plan' if not obs_rows else 'correction'
                label_details.append(detail)
            else:
                teacher.prepare(env)
            obs_rows.append(obs)
            plan_rows.append(np.asarray(teacher.u, float).copy())
            if policy is not None:
                gap.append(float(np.max(np.abs(actor.plan(env)-plan_rows[-1]))))
        env.step(actor.action(env))
    outcome = flight_result(env, time.perf_counter()-started)
    close_evidence(env)
    result = dict(result=outcome, actor=who, obs=np.asarray(obs_rows, float),
                  plans=np.asarray(plan_rows, float),
                  max_plan_gap=(float(max(gap)) if gap else None))
    if label_diagnostics:
        result['label_status'] = np.asarray([d['status'] for d in label_details], dtype=str)
        result['label_trace_json'] = np.asarray([_label_trace_json(d)
                                                 for d in label_details], dtype=str)
    return result
