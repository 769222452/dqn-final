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
STATUS_SCHEMA_V3 = 'v4r-mbrl-policy/3'  # Historical diagnostic-only contract.
STATUS_SCHEMA = 'v4r-mbrl-policy/4'
# An anchored checkpoint carries the first head's own frozen feature transform.
ANCHORED_SCHEMA = 'v4r-mbrl-policy/5'
LABEL_CONTRACT = 'v4r-teacher-label-status/2'
LABEL_STATUSES = frozenset(('ACCEPTED_IMPROVEMENT', 'FEASIBLE_HOLD',
                            'FAILED_HOLD', 'NOMINAL_CANDIDATE_ONLY',
                            'CLIPPED_TARGET_REJECTED'))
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


def _fit_counts(visits):
    """Each visit contributes (held out, all labels, labels used by either head)."""
    out = {f'{fold}_{unit}': 0 for fold in ('total', 'fitted', 'holdout', 'excluded')
           for unit in ('flights', 'plans')}
    for held, total, used in visits:
        fold = 'holdout' if held else 'fitted'
        out['total_flights'] += 1
        out['total_plans'] += total
        out[f'{fold}_flights'] += int(used > 0)
        out[f'{fold}_plans'] += used
        out['excluded_flights'] += int(used == 0)
        out['excluded_plans'] += total - used
    return out


def _collection_visits(policy, collections):
    # Historical policies retained only aggregate counts. Reconstruct the same
    # round-qualified sample names and short-visit filter as train_policy.
    repeated = (policy.get('fit_identity') or {}).get('repeated_scenarios', False)
    held = set(policy['holdout_scenarios'])
    remaining = set(policy['fit_cases'])
    if len(remaining) != policy['n_flights']:
        raise ValueError('duplicate or missing policy fit case')
    groups = set()
    for i, index in enumerate(collections):
        for row in index['flights']:
            total = row['n_plans']
            if type(total) is not int or total < 0:
                raise ValueError('invalid plan count')
            if total < 2:
                continue
            case = row['case']
            name = f'r{i}_{case}' if repeated else case
            if name not in remaining:
                raise ValueError(f'unexpected or duplicate fit case: {name}')
            remaining.remove(name)
            group = case.rsplit('_', 1)[0]
            groups.add(group)
            used = total
            if policy['schema'] in (STATUS_SCHEMA_V3, STATUS_SCHEMA, ANCHORED_SCHEMA):
                counts = row.get('label_status_counts')
                if (not isinstance(counts, dict) or set(counts) - LABEL_STATUSES
                        or any(type(n) is not int or n < 0 for n in counts.values())
                        or sum(counts.values()) != total):
                    raise ValueError(f'invalid label counts for {name}')
                used = sum(counts.get(k, 0) for k in TRAINABLE_LABEL_STATUSES)
            yield group in held, total, used
    if remaining or not held <= groups:
        raise ValueError('incomplete collection or mismatched holdout scenarios')


def policy_fit_counts(policy, collections=None):
    """Report cumulative visits after the short-flight filter, before and after label exclusion.

    Pass verified collection indices from R0 onward for legacy models or to
    cross-check a new model. A partly usable flight counts once in its fold.
    An excluded flight has no usable labels in either head.
    """
    saved = policy.get('fit_counts')
    if collections is None and saved is None:
        raise ValueError('historical fit counts require the original collection indices')
    counts = saved if collections is None else _fit_counts(_collection_visits(policy, collections))
    if (not isinstance(counts, dict) or counts.keys() != _fit_counts(()).keys()
            or any(type(n) is not int or n < 0 for n in counts.values())
            or (saved is not None and saved != counts)):
        raise ValueError('invalid or inconsistent policy fit counts')
    for unit in ('flights', 'plans'):
        total = counts[f'total_{unit}']
        if (total != policy[f'n_{unit}']
                or total != sum(counts[f'{k}_{unit}'] for k in ('fitted', 'holdout', 'excluded'))):
            raise ValueError(f'inconsistent policy {unit} denominator')
    for fold in ('fitted', 'holdout', 'excluded'):
        if counts[f'{fold}_flights'] > counts[f'{fold}_plans']:
            raise ValueError(f'inconsistent {fold} flight and plan counts')
    if policy['schema'] in (STATUS_SCHEMA_V3, STATUS_SCHEMA, ANCHORED_SCHEMA):
        label = policy['label_training']
        for prefix, fold in [('train', 'fitted'), ('holdout', 'holdout')]:
            if counts[f'{fold}_plans'] != (label[f'{prefix}_plan_labels']
                                          + label[f'{prefix}_correction_labels']):
                raise ValueError(f'inconsistent {fold} label counts')
    elif counts['excluded_plans']:
        raise ValueError('legacy fit cannot exclude individual labels')
    return dict(counts)


def initial_ledger(samples, keys, groups, statuses, targets, held):
    """The first-label evidence must agree on cache hits as well as at fit time."""
    from target_rl.plan_identity import content_hash
    first, duplicate = {}, set()
    for i, (sample, key, group, status, target) in enumerate(
            zip(samples, keys, groups, statuses, targets, strict=True)):
        if not isinstance(key, str) or not key:
            raise ValueError('bad first-case key')
        j = first.setdefault(key, i)
        if j != i:
            if (group != groups[j] or status[0] != statuses[j][0]
                    or not np.array_equal(sample[1][0], samples[j][1][0])
                    or not np.array_equal(sample[2][0], samples[j][2][0])
                    or not np.array_equal(target[0], targets[j][0])):
                raise ValueError('inconsistent first observation, group, target or status')
            duplicate.add(i)
    data = [(k, str(groups[i]), groups[i] in held, str(statuses[i][0]),
             samples[i][1][0].tolist(), samples[i][2][0].tolist(), targets[i][0].tolist())
            for k, i in sorted(first.items())]
    kept = [row[2] for row in data if row[3] in TRAINABLE_LABEL_STATUSES]
    counts = dict(rule='once_per_case', duplicate_visits=len(duplicate),
                  effective_train=kept.count(False), effective_holdout=kept.count(True))
    return duplicate, content_hash(data), counts


def fit_policy(samples, drag_model, certifier_q_margin=None, hidden=HIDDEN, seed=20261208,
               holdout_frac=.25, cfg=TRAIN, fit_identity=None, scenario_groups=None,
               label_statuses=None, training_targets=None, *, holdout_groups=None,
               initial_case_keys=None, initial_anchor=None):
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
    if (label_statuses is None) != (training_targets is None):
        raise ValueError('Status-aware fitting requires the validated training targets')
    if label_statuses is not None:
        if len(label_statuses) != len(samples):
            raise ValueError('Label status arrays do not match policy-fit flights')
        label_statuses = [np.asarray(status) for status in label_statuses]
        training_targets = [np.asarray(target, float) for target in training_targets]
        if len(training_targets) != len(samples):
            raise ValueError('Training target arrays do not match policy-fit flights')
        for (_, obs, plans), status, targets in zip(samples, label_statuses, training_targets):
            if status.shape != (len(obs),) or status.dtype.kind not in 'US' or \
                    not set(status.tolist()) <= LABEL_STATUSES:
                raise ValueError('Unknown or misaligned teacher label status')
            if targets.shape != plans.shape or not np.isfinite(targets).all():
                raise ValueError('Invalid validated training target shape or values')
            expected = np.asarray(plans, float).copy()
            for j in range(1, len(expected)):
                expected[j] = _executable_target(obs[j, -6:], expected[j])
            if not np.array_equal(targets, expected):
                raise ValueError('Validated target differs from the actual clipped training plan')
    lo, hi = bounds()
    if scenario_groups is not None and len(scenario_groups) != len(samples):
        raise ValueError('Scenario groups do not match policy-fit flights')
    scen = np.array(scenario_groups if scenario_groups is not None else
                    [c.rsplit('_', 1)[0] for c in names])
    uniq = np.unique(scen)
    rng = np.random.default_rng(seed)
    if holdout_groups is None:
        hold = set(rng.choice(uniq, int(round(len(uniq)*holdout_frac)), replace=False).tolist())
    else:
        hold = set(holdout_groups)
        if (scenario_groups is None or not hold or len(hold) != len(holdout_groups)
                or not hold < set(uniq.tolist())):
            raise ValueError('explicit holdout must be a nonempty proper subset of observed groups')
    tr = [i for i in range(len(samples)) if scen[i] not in hold]
    te = [i for i in range(len(samples)) if scen[i] in hold]
    # Optional paired study. Keep all visits in the ledger. An exactly repeated
    # first label has one vote in both the plan loss and the input scaler.
    duplicate = set()
    if initial_case_keys is not None:
        if label_statuses is None or len(initial_case_keys) != len(samples):
            raise ValueError('first-case weighting requires qualified labels and one key per visit')
        duplicate, ledger, first_counts = initial_ledger(
            samples, initial_case_keys, scen, label_statuses, training_targets, hold)
        if fit_identity and fit_identity.get('initial_data_sha256', ledger) != ledger:
            raise ValueError('First-label history changed')

    def scale_rows(i):
        obs = samples[i][1]
        if label_statuses is None:
            return obs
        keep = np.isin(label_statuses[i], list(TRAINABLE_LABEL_STATUSES))
        if i in duplicate:
            keep[0] = False
        return obs[keep]

    X = np.concatenate([scale_rows(i) for i in tr])
    if len(X) == 0:
        raise ValueError('No trainable teacher labels in the training fold')
    mean, std = X.mean(axis=0), X.std(axis=0)+1e-8

    def split(indices, head):
        Xs, Ys = [], []
        for i in indices:
            obs, plans = samples[i][1], samples[i][2]
            targets = plans if training_targets is None else training_targets[i]
            if head == 0:
                keep = np.ones(1, bool) if label_statuses is None else \
                    np.isin(label_statuses[i][:1], list(TRAINABLE_LABEL_STATUSES))
                if i in duplicate:
                    keep[0] = False
                Xs.append(obs[:1][keep])
                Ys.append(((targets[:1]-lo)/(hi-lo))[keep])
            else:
                delta = (np.clip(plans[1:]-obs[1:, -6:], -DELTA, DELTA) if training_targets is None else
                         targets[1:]-obs[1:, -6:])
                keep = np.ones(len(delta), bool) if label_statuses is None else \
                    np.isin(label_statuses[i][1:], list(TRAINABLE_LABEL_STATUSES))
                Xs.append(obs[1:][keep])
                Ys.append(((delta+DELTA)/(2.*DELTA))[keep])
        x, y = np.concatenate(Xs), np.concatenate(Ys)
        if not len(x):
            raise ValueError('No trainable teacher labels for policy head %d in this fold' % head)
        return (x-mean)/std, y

    anchor_scale = None
    if initial_anchor is not None:
        a = verify_policy(initial_anchor)
        old, new = a['fit_identity'], fit_identity
        fields = ('experiment', 'variant', 'initial_data_sha256', 'geometry_lock',
                  'teacher', 'holdout_sha256', 'fit_seed')
        if (initial_case_keys is None or not new or not old or not new.get('initial_data_sha256')
                or new.get('variant') != 'anchored' or a['schema'] != STATUS_SCHEMA
                or new.get('anchor_sha256') != a['sha256'] or not old.get('plan_data')
                or len(new['plan_data']) <= len(old['plan_data'])
                or new['plan_data'][:len(old['plan_data'])] != old['plan_data']
                or a['certifier_q_margin'] != certifier_q_margin
                or a['seed'] != seed or a['hidden'] != hidden or a['training'] != cfg
                or a['holdout_scenarios'] != sorted(hold) or a['drag_model'] != drag_model
                or any(old.get(k) != new.get(k) for k in fields)):
            raise ValueError('Incompatible initial anchor')
        anchor_scale = dict(mean=a['obs_mean'], std=a['obs_std'], source=a['sha256'])
    heads, diags = [], []
    for head in (0, 1):
        if head == 0 and anchor_scale is not None:
            heads.append(deepcopy(a['plan_head']))
            diags.append(deepcopy(a['plan_diagnostics']))
            continue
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
    out['fit_counts'] = _fit_counts(
        (scen[i] in hold, len(plans), len(plans) if label_statuses is None else
         sum(s in TRAINABLE_LABEL_STATUSES for s in label_statuses[i]))
        for i, (_, _, plans) in enumerate(samples))
    if label_statuses is not None:
        from collections import Counter
        counts = dict(sorted(Counter(str(s) for status in label_statuses for s in status).items()))
        # fit_counts describes eligibility, before optional reweighting.
        def first_count(indices):
            return sum(label_statuses[i][0] in TRAINABLE_LABEL_STATUSES for i in indices)

        out['label_training'] = dict(schema=LABEL_CONTRACT, raw_status_counts=counts,
                                     excluded_statuses=sorted(LABEL_STATUSES-TRAINABLE_LABEL_STATUSES),
                                     train_plan_labels=first_count(tr),
                                     train_correction_labels=len(split(tr, 1)[0]),
                                     holdout_plan_labels=first_count(te),
                                     holdout_correction_labels=len(split(te, 1)[0]))
        if initial_case_keys is not None:
            out['first_weighting'] = first_counts
    if anchor_scale is not None:
        out['schema'] = ANCHORED_SCHEMA
        out['initial_scale'] = deepcopy(anchor_scale)
    out['sha256'] = content_hash(out)
    return out


def verify_policy(policy, *, cfg=None):
    from target_rl.plan_identity import content_hash
    from . import drag_nn, drag_residual
    from .paired_identity import check_policy_contract
    if not isinstance(policy, dict) or policy.get('schema') not in (SCHEMA, STATUS_SCHEMA_V3, STATUS_SCHEMA, ANCHORED_SCHEMA) or policy.get('sha256') != content_hash(
            {k: v for k, v in policy.items() if k != 'sha256'}):
        raise ValueError('Policy identity mismatch')
    if policy['schema'] in (STATUS_SCHEMA_V3, STATUS_SCHEMA, ANCHORED_SCHEMA):
        label = policy.get('label_training')
        expected_excluded = (sorted(LABEL_STATUSES-TRAINABLE_LABEL_STATUSES)
                             if policy['schema'] != STATUS_SCHEMA_V3 else
                             sorted((LABEL_STATUSES-{'CLIPPED_TARGET_REJECTED'})-TRAINABLE_LABEL_STATUSES))
        expected_contract = LABEL_CONTRACT if policy['schema'] != STATUS_SCHEMA_V3 else 'v4r-teacher-label-status/1'
        if not isinstance(label, dict) or label.get('schema') != expected_contract or \
                label.get('excluded_statuses') != expected_excluded:
            raise ValueError('Policy label-status training identity mismatch')
    # Archived models can be checked without loading the caller's default task.
    # An explicit config additionally binds the ratio range to that experiment.
    try:
        box = np.asarray(policy['bounds'])
        if (box.shape != (2, 6) or box.dtype.kind not in 'iuf'
                or not np.isfinite(box).all() or not (box[0] < box[1]).all()):
            raise ValueError('invalid policy bounds')
        if cfg is None:
            cfg = {'predictor_corrector': {'r_bounds': box[:, 0]}}
        check_policy_contract(policy, cfg)
        anchored = policy['schema'] == ANCHORED_SCHEMA
        fit = policy.get('fit_identity') or {}
        if anchored != ('initial_scale' in policy) or anchored != ('anchor_sha256' in fit):
            raise ValueError('Inconsistent initial head contract')
        if anchored:
            scale = policy['initial_scale']
            if (not isinstance(scale, dict) or set(scale) != {'mean', 'std', 'source'}
                    or not isinstance(scale['source'], str) or len(scale['source']) != 64
                    or scale['source'] != fit['anchor_sha256'] or fit.get('variant') != 'anchored'
                    or not fit.get('initial_data_sha256') or 'first_weighting' not in policy):
                raise ValueError('Invalid initial anchor identity')
            for key in ('mean', 'std'):
                x = np.asarray(scale[key])
                if (x.dtype.kind not in 'fiu' or x.shape != (OBS_DIM,) or not np.isfinite(x).all()
                        or (key == 'std' and (x <= 0).any())):
                    raise ValueError('Invalid initial head normalization')
        margin = policy['certifier_q_margin']
        if margin is not None and (type(margin) not in (float, int) or not 0 <= margin < 1):
            raise ValueError('invalid policy margin')
        if 'fit_counts' in policy:
            policy_fit_counts(policy)
        drag = policy['drag_model']
        if not isinstance(drag, dict) or drag.get('schema') not in (drag_nn.SCHEMA, drag_residual.SCHEMA):
            raise ValueError('invalid embedded drag model')
        drag_residual.verify_model(drag)
    except (KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError('incomplete or malformed policy contract') from exc
    return policy


# ---------------------------------------------------------------------------------------------- flight
def feature_scale(policy, *, initial):
    if initial and policy.get('schema') == ANCHORED_SCHEMA:
        scale = policy['initial_scale']
        return np.asarray(scale['mean'], float), np.asarray(scale['std'], float)
    return np.asarray(policy['obs_mean'], float), np.asarray(policy['obs_std'], float)


class PolicyController:
    """One forward pass per cycle; no optimization at flight time."""

    def __init__(self, env, policy):
        self.policy = verify_policy(deepcopy(policy))
        lock = (self.policy.get('fit_identity') or {}).get('geometry_lock')
        if lock is not None:
            # A fixed inner checkpoint has a valid network signature too.
            # Reject accidental deployment through the generic morphing entry.
            if getattr(env, 'morph', None) is not False:
                raise ValueError('fixed-only checkpoint requires a locked flight')
            from target_rl.chain import core
            sim = core(env.phys)['env']
            if sim.db.ids[sim.start] != lock:
                raise ValueError('fixed checkpoint geometry differs from the plant')
        self.learned = LearnedDrag(self.policy['drag_model'])
        self.heads = [[np.asarray(p, float) for p in self.policy[h]]
                      for h in ('plan_head', 'correction_head')]
        self.mean, self.std = feature_scale(self.policy, initial=False)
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
        mean, std = feature_scale(self.policy, initial=True) if self.u is None else (self.mean, self.std)
        obs = ((observe(env, self.learned, prev)-mean)/std)[None, :]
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
        action = action_to_target(env, cl, wl)
        sink = getattr(self, 'decision_log', None)
        if sink is not None:
            from target_rl.flight import decode
            ic, iw = decode(action, env.morph)
            sink.append(dict(t=float(env.t), morph=bool(env.morph), cycle=self.cycles,
                             retained=self.u.tolist(), capped=flown.tolist(),
                             continuous_cl=float(cl), continuous_w=float(wl),
                             action=int(action), delta_cl=float(env.w['cl_levels'][ic]),
                             requested_w=float(env.w['w_levels'][iw])))
        return action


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


def _executable_target(prev, raw):
    """Reconstruct exactly the correction represented by a clipped loss target."""
    delta = np.asarray(raw, float)-np.asarray(prev, float)
    if np.all(np.abs(delta) <= DELTA):
        return np.asarray(raw, float).copy()
    return np.asarray(prev, float)+np.clip(delta, -DELTA, DELTA)


def _qualified_training_target(teacher, env, prev, detail, *, initial):
    """Validate the exact plan used by the correction head after DELTA clipping.

    The teacher's original plan is never replaced in the flight or raw label.
    A clipped correction is a *different* plan and earns its own nominal
    feasibility/nonworsening check before it may supervise either fold.
    """
    raw = np.asarray(teacher.u, float)
    prev = np.asarray(prev, float)
    target = raw.copy() if initial else _executable_target(prev, raw)
    if not np.isfinite(target).all():
        raise ValueError('Nonfinite teacher training target')
    original_status = detail['status']
    detail['teacher_status'] = original_status
    detail['training_target'] = target.tolist()
    detail['executable_delta'] = None if initial else (target-prev).tolist()
    if initial:
        detail['clip_validation'] = dict(performed=False, reason='ABSOLUTE_PLAN_NO_DELTA')
        return target
    if np.array_equal(target, raw):
        detail['clip_validation'] = dict(performed=False, reason='NO_CLIPPING')
        return target
    if original_status != 'ACCEPTED_IMPROVEMENT':
        detail['clip_validation'] = dict(performed=False, reason='LABEL_ALREADY_EXCLUDED')
        return target

    base = teacher._predict(env, prev, tag='label_clipped_base')
    trial = teacher._predict(env, target, tag='label_clipped_training_target')

    def evidence(row):
        end = np.asarray(row['endpoint'], float)
        complete = bool(row['complete'] and np.isfinite(end).all())
        feasible = bool(complete and row['feasible'])
        score = None
        if complete:
            errors = (end-[env.target.range_km, env.target.speed_mps])/[1., 10.]
            score = float(errors@errors) if np.isfinite(errors).all() else None
        return dict(complete=complete, feasible=feasible, score=score,
                    t_end=row.get('t_end'), reason=row.get('reason'),
                    min_margin=row.get('min_margin'), endpoint=end.tolist())

    base_evidence, trial_evidence = evidence(base), evidence(trial)
    acceptable = bool(trial_evidence['feasible'] and trial_evidence['score'] is not None and
                      (not base_evidence['feasible'] or
                       (base_evidence['score'] is not None and
                        trial_evidence['score'] <= base_evidence['score'])))
    detail['clip_validation'] = dict(performed=True, base=base_evidence,
                                     training_target=trial_evidence,
                                     target_range_km=float(env.target.range_km),
                                     target_speed_mps=float(env.target.speed_mps),
                                     nonworsening_or_feasibility_gain=acceptable,
                                     comparison='same_state_nominal_prediction_scale_1km_10mps')
    if not acceptable:
        detail['status'] = 'CLIPPED_TARGET_REJECTED'
    return target


def validate_label_record(obs, raw, target, status, detail, *, initial):
    """Fail closed if a /4 status does not describe its *actual* loss target.

    The collection stores raw teacher plans for the full failure denominator and
    separate executable plans for supervision.  This check is run both before
    writing a collection and before a status-aware fit reads one.
    """
    raw = np.asarray(raw, float)
    target = np.asarray(target, float)
    obs = np.asarray(obs, float)
    original = detail.get('teacher_status')
    if (raw.shape != (6,) or target.shape != (6,) or obs.shape != (OBS_DIM,) or
            not np.isfinite(raw).all() or not np.isfinite(target).all() or
            original not in LABEL_STATUSES-{'CLIPPED_TARGET_REJECTED'} or
            status not in LABEL_STATUSES or detail.get('status') != status):
        raise ValueError('Diagnostic label trace, status and training target differ')
    prev = obs[-6:]
    expected = raw if initial else _executable_target(prev, raw)
    if (not np.array_equal(target, expected) or detail.get('training_target') != target.tolist() or
            detail.get('raw_delta') != (raw-prev).tolist() or
            detail.get('label_role') != ('absolute_plan' if initial else 'correction') or
            detail.get('executable_delta') != (None if initial else (target-prev).tolist())):
        raise ValueError('Diagnostic label trace, status and training target differ')
    check = detail.get('clip_validation')
    if not isinstance(check, dict):
        raise ValueError('Diagnostic label has no clipped-target qualification')
    if initial or np.array_equal(raw, target) or original != 'ACCEPTED_IMPROVEMENT':
        reason = ('ABSOLUTE_PLAN_NO_DELTA' if initial else
                  'NO_CLIPPING' if np.array_equal(raw, target) else 'LABEL_ALREADY_EXCLUDED')
        if check.get('performed') is not False or check.get('reason') != reason or status != original:
            raise ValueError('Diagnostic label qualification differs from recorded status')
        return
    if check.get('performed') is not True or check.get('comparison') != \
            'same_state_nominal_prediction_scale_1km_10mps':
        raise ValueError('Clipped teacher label lacks same-state nominal validation')
    target_endpoint = np.array([check.get('target_range_km'), check.get('target_speed_mps')], float)
    if not np.isfinite(target_endpoint).all():
        raise ValueError('Clipped teacher label has invalid target')
    for key in ('base', 'training_target'):
        row = check.get(key)
        if not isinstance(row, dict) or type(row.get('complete')) is not bool or \
                type(row.get('feasible')) is not bool or (row['feasible'] and not row['complete']):
            raise ValueError('Clipped teacher label has invalid nominal evidence')
        endpoint = np.asarray(row.get('endpoint'), float)
        if endpoint.shape != (2,):
            raise ValueError('Clipped teacher label has invalid nominal endpoint')
        score = row.get('score')
        if row['complete']:
            expected_score = float(np.sum(((endpoint-target_endpoint)/[1., 10.])**2))
            if not np.isfinite(expected_score) or type(score) not in (float, int) or \
                    not np.isclose(score, expected_score, rtol=1e-12, atol=1e-12):
                raise ValueError('Clipped teacher label has invalid nominal score')
        elif score is not None:
            raise ValueError('Incomplete nominal prediction cannot have a score')
    base, trial = check['base'], check['training_target']
    acceptable = bool(trial['feasible'] and
                      (not base['feasible'] or trial['score'] <= base['score']))
    if check.get('nonworsening_or_feasibility_gain') is not acceptable or \
            status != ('ACCEPTED_IMPROVEMENT' if acceptable else 'CLIPPED_TARGET_REJECTED'):
        raise ValueError('Clipped label qualification differs from recorded status')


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
    training_target_rows = [] if label_diagnostics else None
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
                detail['label_role'] = 'absolute_plan' if not obs_rows else 'correction'
                target = _qualified_training_target(teacher, env, prev, detail,
                                                     initial=not obs_rows)
                validate_label_record(obs, teacher.u, target, detail['status'], detail,
                                      initial=not obs_rows)
                training_target_rows.append(target)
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
        result['training_targets'] = np.asarray(training_target_rows, float)
    return result
