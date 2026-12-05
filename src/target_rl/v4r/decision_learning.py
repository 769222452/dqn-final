"""Decision-aligned fitting and empirical calibration, retaining original G/H.

Only fitting/OOB/inner groups choose weights, checkpoints or score parameters.
Continuous terminal predictions have no veto. Physical certification and the
existing full-flight acceptance gates remain outside this supervised selector.
"""
from copy import deepcopy
import numpy as np

from target_rl.plan_identity import content_hash
from . import action_learning as A
from . import learning as L
from .observation import names_units


def action_weights(target):
    """All labels retain positive mass; rescue/loss actions get a distinct class."""
    g, h = target[:, 0], target[:, 1]
    categories = [h > 0, h < 0, (h == 0) & (g > 1e-9),
                  (h == 0) & (g < -1e-9), (h == 0) & (np.abs(g) <= 1e-9)]
    counts = np.stack([m.sum(axis=1) for m in categories], axis=1)
    present = (counts > 0).sum(axis=1)
    balanced = np.zeros_like(g)
    for j, mask in enumerate(categories):
        balanced += mask / (present * np.maximum(counts[:, j], 1))[:, None]
    weights = 0.5 / g.shape[1] + 0.5 * balanced
    if not np.allclose(weights.sum(axis=1), 1.) or not np.all(weights > 0):
        raise ValueError('Incomplete outcome classification for action weights')
    return weights


def loss_grad(params, x, target, a0, action_features, l2=0., sample_weight=None,
              ranking_weight=0.25):
    n, heads, actions = target.shape
    if heads != 4 or actions != 32 or len(x) != n:
        raise ValueError('Decision learning requires all 32 action labels and four heads')
    activations = [A.inputs(x, action_features)]
    for j, (weight, bias) in enumerate(params):
        value = activations[-1] @ weight + bias
        activations.append(np.tanh(value) if j < len(params)-1 else value)
    output = activations[-1].reshape(n, actions, heads).transpose(0, 2, 1).copy()
    rows = np.arange(n)
    output[:, :2] -= output[rows, :2, a0][:, :, None]
    error = output-target
    sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
    if sw.shape != (n,) or not np.isfinite(sw).all() or np.any(sw <= 0):
        raise ValueError('Invalid state weights')
    sw = sw/sw.sum()
    aw = action_weights(target)
    weight = sw[:, None, None]*A.LOSS_WEIGHTS[None, :, None]*aw[:, None, :]
    loss = .5*float(np.sum(error*error*weight))
    grad = error*weight
    # Regret-weighted ordering relative to the complete set of tied best labels.
    # The true G labels remain unchanged; no synthetic successful outcome exists.
    truth = target[:, 0]
    best = truth.max(axis=1, keepdims=True)
    tied = np.abs(truth-best) <= 1e-12
    best_mass = tied/tied.sum(axis=1, keepdims=True)
    gap = best-truth
    ranked = gap > 1e-9
    pair_mass = ranked/np.maximum(ranked.sum(axis=1, keepdims=True), 1)
    best_prediction = np.sum(output[:, 0]*best_mass, axis=1, keepdims=True)
    hinge = np.maximum(gap-(best_prediction-output[:, 0]), 0.)
    pair_weight = ranking_weight*sw[:, None]*pair_mass
    loss += .5*float(np.sum(pair_weight*hinge**2))
    pair_grad = pair_weight*hinge
    grad[:, 0] += pair_grad-best_mass*pair_grad.sum(axis=1, keepdims=True)
    grad[rows, :2, a0] -= grad[:, :2].sum(axis=2)
    grad = grad.transpose(0, 2, 1).reshape(n*actions, heads)
    grads = [None]*len(params)
    for j in range(len(params)-1, -1, -1):
        w, _ = params[j]
        grads[j] = (activations[j].T @ grad+l2*w, grad.sum(axis=0))
        if j:
            grad = (grad @ w.T)*(1-activations[j]**2)
    return loss+.5*l2*sum(float(np.sum(w*w)) for w, _ in params), grads


def selection_metrics(target, choice, a0, groups):
    groups = np.asarray(groups)
    rows = np.arange(len(choice))
    gains, hits = target[rows, 0, choice], target[rows, 1, choice]
    scenario_g = [float(gains[groups == g].mean()) for g in np.unique(groups)]
    return dict(mean_advantage=float(gains.mean()), scenario_mean_advantage=float(np.mean(scenario_g)),
                net_hit_change=int(hits.sum()), rescued_hits=int((hits > 0).sum()),
                lost_hits=int((hits < 0).sum()), selected_nonparent=int((choice != a0).sum()),
                negative_selections=int((gains < -1e-9).sum()),
                negative_selection_fraction=float(np.mean(gains[choice != a0] < -1e-9))
                if np.any(choice != a0) else 0.,
                regret=float((target[:, 0].max(axis=1)-gains).mean()),
                states=len(rows), scenarios=len(scenario_g))


def _admissible(metrics):
    return metrics['scenario_mean_advantage'] > 0 and metrics['net_hit_change'] >= 0


def checkpoint_key(metrics, validation_loss, step):
    """Prefer measured non-harmful decision value; MSE is the no-signal fallback."""
    if _admissible(metrics):
        return (1, metrics['scenario_mean_advantage'], metrics['net_hit_change'],
                -validation_loss, -step)
    return (0, -validation_loss, 0, 0, -step)


def fit_member(x, target, a0, groups, seed, spec, hidden=(16, 16), steps=3000,
               learning_rate=.003, l2=.001, parent_hit=None):
    x, target = np.asarray(x, float), np.asarray(target, float)
    a0, groups = np.asarray(a0, int), np.asarray(groups, str)
    if target.shape != (len(x), 4, 32) or not np.isfinite(target).all() or not np.isfinite(x).all():
        raise ValueError('Incomplete or nonfinite decision dataset')
    unique = np.unique(groups)
    if len(unique) < 3 or steps < 1:
        raise ValueError('At least three scenario groups and a positive step budget required')
    rng = np.random.default_rng(seed)
    for _ in range(100):
        boot = rng.choice(unique, len(unique), replace=True)
        oob = ~np.isin(groups, boot)
        if oob.any():
            break
    else:
        raise RuntimeError('No scenario-disjoint OOB draw')
    indices = np.concatenate([np.flatnonzero(groups == g) for g in boot])
    state_weight = np.ones(len(x)); balance = None
    if parent_hit is not None:
        parent_hit = np.asarray(parent_hit, bool)
        if parent_hit.shape != (len(x),):
            raise ValueError('Invalid parent outcome array')
        counts = np.bincount(parent_hit[indices].astype(int), minlength=2)
        if np.all(counts > 0):
            balance = (len(indices)/(2*counts)).tolist()
            state_weight = np.asarray(balance)[parent_hit.astype(int)]
    mean, scale = L._normalizer(x[indices])
    train, valid = (x[indices]-mean)/scale, (x[oob]-mean)/scale
    af = A.descriptors(); dims = (x.shape[1]+len(af[0]),)+tuple(hidden)+(4,)
    params = [(rng.normal(0, 1/np.sqrt(a), (a, b)), np.zeros(b)) for a, b in zip(dims[:-1], dims[1:])]
    moment = [(np.zeros_like(w), np.zeros_like(b)) for w, b in params]
    variance = deepcopy(moment)
    normalizer = dict(mean=mean.tolist(), scale=scale.tolist())
    best = None; history = []
    for step in range(1, int(steps)+1):
        _, grads = loss_grad(params, train, target[indices], a0[indices], af, l2,
                             state_weight[indices], spec['ranking_weight'])
        updated = []
        for j, ((w, b), (gw, gb)) in enumerate(zip(params, grads)):
            mw, mb = moment[j]; vw, vb = variance[j]
            mw, mb = .9*mw+.1*gw, .9*mb+.1*gb
            vw, vb = .999*vw+.001*gw*gw, .999*vb+.001*gb*gb
            moment[j] = mw, mb; variance[j] = vw, vb
            updated.append((w-learning_rate*(mw/(1-.9**step))/(np.sqrt(vw/(1-.999**step))+1e-8),
                            b-learning_rate*(mb/(1-.9**step))/(np.sqrt(vb/(1-.999**step))+1e-8)))
        params = updated
        if step % spec['checkpoint_every'] == 0 or step == steps:
            error, _ = loss_grad(params, valid, target[oob], a0[oob], af,
                                 sample_weight=state_weight[oob], ranking_weight=spec['ranking_weight'])
            member = _member(params, normalizer)
            prediction = A.predict(member, x[oob], a0[oob])
            choice = L.choose(prediction[:, 0], a0[oob], spec['checkpoint_margin'])
            metrics = selection_metrics(target[oob], choice, a0[oob], groups[oob])
            key = checkpoint_key(metrics, error, step)
            history.append(dict(step=step, validation_loss=float(error), **metrics))
            if best is None or key > best[0]:
                best = key, step, deepcopy(params), float(error), metrics
    if best is None or not np.isfinite(best[3]):
        raise RuntimeError('No finite decision checkpoint')
    result = _member(best[2], normalizer)
    result.update(seed=int(seed), bootstrap_groups=boot.tolist(),
                  oob_groups=unique[~np.isin(unique, boot)].tolist(),
                  baseline_hit_loss_balance=balance, checkpoint_step=best[1],
                  checkpoint_metrics=best[4], validation_loss=best[3],
                  checkpoint_history=history, decision_training=deepcopy(spec),
                  trained_steps=int(steps))
    return result


def _member(params, normalizer):
    return dict(schema=A.MEMBER_SCHEMA, heads=A.HEADS, n_actions=32,
                action_features=A.descriptors().tolist(), loss_weights=A.LOSS_WEIGHTS.tolist(),
                normalizer=normalizer,
                layers=[dict(weight=w.tolist(), bias=b.tolist()) for w, b in params])


def make_support(x, groups, active_time, cfg):
    """Radius is calibrated only by leave-one-whole-scenario-out fit distances."""
    x, groups = np.asarray(x, float), np.asarray(groups, str)
    if len(np.unique(groups)) < 3 or not np.isfinite(x).all():
        raise ValueError('Insufficient finite fitting groups for support')
    mean, scale = L._normalizer(x)
    variable = np.std(x, axis=0) >= 1e-9
    if not variable.any():
        raise ValueError('No varying observed features for support')
    reference = ((x-mean)/scale)[:, variable]
    distances = np.sqrt(np.mean((reference[:, None]-reference[None, :])**2, axis=2))
    distances[groups[:, None] == groups[None, :]] = np.inf
    nearest = distances.min(axis=1)
    q = cfg['v4r']['decision_learning']['support_quantile']
    radius = max(float(np.quantile(nearest, q, method='higher')), 1e-12)
    return dict(schema='v4r-group-nearest-support/1', active_time_s=float(active_time),
                remaining_time_s=float(cfg['mission']['duration_s']-active_time),
                mean=mean.tolist(), scale=scale.tolist(), variable=variable.tolist(),
                references=reference.tolist(), reference_groups=groups.tolist(),
                radius=radius, quantile=q, fit_group_excluded_nearest=nearest.tolist(),
                fitting_groups=np.unique(groups).tolist())


def support_mask(guard, x):
    x = np.asarray(x, float)
    mean, scale = np.asarray(guard['mean']), np.asarray(guard['scale'])
    variable = np.asarray(guard['variable'], bool)
    finite = np.isfinite(x).all(axis=1)
    constant = np.all(np.abs(x[:, ~variable]-mean[~variable]) <= 1e-7, axis=1)
    standardized = ((x-mean)/scale)[:, variable]
    references = np.asarray(guard['references'])
    distance = np.sqrt(np.mean((standardized[:, None]-references[None, :])**2, axis=2)).min(axis=1)
    return (finite & constant & (distance <= guard['radius']+1e-12) &
            (np.abs(x[:, 3]-guard['remaining_time_s']) <= 1e-7))


def validate_support(guard, cfg):
    features = len(names_units(cfg))
    mean, scale = np.asarray(guard['mean']), np.asarray(guard['scale'])
    variable = np.asarray(guard['variable'], bool)
    refs = np.asarray(guard['references'])
    if (guard['schema'] != 'v4r-group-nearest-support/1' or mean.shape != (features,) or
            scale.shape != mean.shape or variable.shape != mean.shape or not variable.any() or
            not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0) or
            refs.ndim != 2 or refs.shape[1] != variable.sum() or not np.isfinite(refs).all() or
            len(refs) != len(guard['reference_groups']) or
            not np.isfinite(guard['radius']) or guard['radius'] <= 0 or
            guard['quantile'] != cfg['v4r']['decision_learning']['support_quantile'] or
            guard['active_time_s'] not in cfg['v4r']['trust']['decision_times_s'] or
            guard['remaining_time_s'] != cfg['mission']['duration_s']-guard['active_time_s']):
        raise ValueError('Invalid decision support identity')


def choose_stage(stage, x, a0):
    a0 = np.asarray(a0, int)
    if stage.get('abstain', False):
        return a0.copy()
    predictions = np.stack([A.predict(m, x, a0)[:, 0] for m in stage['members']])
    score = predictions.mean(axis=0)-stage['beta']*predictions.std(axis=0)
    return L.choose(score, a0, stage['margin'])


def fit_stage_data(d, parent, cfg, fit_seed, active_time, *, steps=3000):
    spec = cfg['v4r']['decision_learning']; trust = cfg['v4r']['trust']
    if len(np.unique(d['groups'])) < cfg['v4r']['min_labeled_scenarios']:
        raise ValueError('Insufficient independent decision scenarios')
    if not np.all(np.abs(d['X'][:, 3]-(cfg['mission']['duration_s']-active_time)) <= 1e-7):
        raise ValueError('Time-local decision fitting cannot mix clocks')
    development, outer = L.grouped_holdout(d['groups'], fit_seed, trust['outer_fraction'])
    inside, tuning_sub = L.grouped_holdout(d['groups'][development], fit_seed+100000, trust['inner_fraction'])
    fitting = np.zeros(len(outer), bool); tuning = fitting.copy()
    fitting[np.flatnonzero(development)[inside]] = True
    tuning[np.flatnonzero(development)[tuning_sub]] = True
    guard = make_support(d['X'][fitting], d['groups'][fitting], active_time, cfg)
    members = [fit_member(d['X'][fitting], d['Y'][fitting], d['a0'][fitting],
                          d['groups'][fitting], fit_seed*1000+i, spec,
                          hidden=cfg['v4r']['hidden'], steps=steps,
                          parent_hit=d['baseline_hit'][fitting])
               for i in range(cfg['v4r']['ensemble_members'])]
    stage = dict(members=members, trust_guard=guard, decision_learning=deepcopy(spec),
                 hitguard=deepcopy(cfg['v4r']['hitguard']),
                 terminal_guard=deepcopy(cfg['v4r']['terminal_guard']), abstain=False)
    candidates = []
    for beta in spec['score_betas']:
        for margin in spec['margins']:
            stage.update(beta=beta, margin=margin)
            choice = choose_stage(stage, d['X'][tuning], d['a0'][tuning])
            choice = np.where(support_mask(guard, d['X'][tuning]), choice, d['a0'][tuning])
            metrics = selection_metrics(d['Y'][tuning], choice, d['a0'][tuning], d['groups'][tuning])
            candidates.append(dict(beta=beta, margin=margin, metrics=metrics))
    admissible = [r for r in candidates if _admissible(r['metrics'])]
    if admissible:
        winner = max(admissible, key=lambda r:(r['metrics']['scenario_mean_advantage'],
                     r['metrics']['net_hit_change'], r['beta'], r['margin']))
        stage.update(beta=winner['beta'], margin=winner['margin'])
    else:
        stage.update(beta=max(spec['score_betas']), margin=max(spec['margins']), abstain=True)
    choice = choose_stage(stage, d['X'][outer], d['a0'][outer])
    choice = np.where(support_mask(guard, d['X'][outer]), choice, d['a0'][outer])
    metrics = selection_metrics(d['Y'][outer], choice, d['a0'][outer], d['groups'][outer])
    stage.update(schema=L.SCHEMA, parent_policy_hash=parent.identity,
                 experiment_id=parent.manifest.get('experiment_id'),
                 action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                 observation_names_units=[list(r) for r in names_units(cfg)], macro=deepcopy(cfg['macro']),
                 start_rule=deepcopy(cfg['start_rule']), label_continuation=cfg['v4r']['label_continuation'],
                 reward=deepcopy(cfg['reward']), label_hash=d['label_hash'], fit_seed=int(fit_seed),
                 validation=dict(groups=np.unique(d['groups'][outer]).tolist(),
                     fitting_groups=np.unique(d['groups'][fitting]).tolist(),
                     tuning_groups=np.unique(d['groups'][tuning]).tolist(),
                     candidates=candidates, outer_metrics=metrics,
                     passed=bool(_admissible(metrics) and not stage['abstain']),
                     outer_used_for_margin_selection=False,
                     checkpoint_selection='whole_scenario_OOB_only'))
    if 'reuse_provenance' in d:
        stage['reuse_provenance'] = deepcopy(d['reuse_provenance'])
    stage['sha256'] = content_hash(stage)
    return stage


def fit_stage(labels, parent, cfg, fit_seed, active_time, *, steps=3000):
    from .terminal_learning import dataset
    return fit_stage_data(dataset(labels, parent, cfg), parent, cfg, fit_seed, active_time, steps=steps)
