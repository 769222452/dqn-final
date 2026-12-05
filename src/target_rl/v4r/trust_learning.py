"""Time-local approximate policy iteration; independent of physical model code.

One stage may replace its parent at ONE predeclared macro boundary. Its label
continuation and deployed continuation therefore coincide, even after earlier
stages have been accepted. There is no per-flight hidden counter to snapshot.
"""
from copy import deepcopy
import numpy as np

from target_rl import config
from target_rl.plan_identity import content_hash
from . import learning as L
from .observation import names_units, NAMES_UNITS


def expected_config():
    cfg = deepcopy(config.load(config.ROOT/'configs/v4r_morph_no_lookahead.yaml'))
    cfg['experiment']['tag'] = 'v4r_trust_no_lookahead_24h'
    v = cfg['v4r']
    v['profile'] = 'v4r_trust_no_lookahead_24h'
    v['hidden'] = [16, 16]
    v['max_api_rounds'] = 8
    v['splits']['acceptance'] = [27000, 27127]
    v['splits']['test'] = [28000, 28063]
    v['trust'] = dict(schema='v4r-time-local-api/1',
                      decision_times_s=[1152, 1104, 1056, 1008, 960, 912, 864, 816],
                      support_padding_std=0.25, outer_fraction=0.2, inner_fraction=0.2,
                      skip_final_if_no_acceptance=True)
    return cfg


def support_mask(guard, x):
    if guard.get('schema') == 'v4r-group-nearest-support/1':
        from .decision_learning import support_mask as nearest_mask
        return nearest_mask(guard, x)
    x = np.asarray(x, float)
    return (np.isfinite(x).all(axis=1) &
            np.all(x >= np.asarray(guard['lower'])-1e-9, axis=1) &
            np.all(x <= np.asarray(guard['upper'])+1e-9, axis=1) &
            (np.abs(x[:, 3]-guard['remaining_time_s']) <= 1e-7))


def validate_guard(guard, cfg):
    if cfg['v4r'].get('decision_learning'):
        from .decision_learning import validate_support
        return validate_support(guard, cfg)
    spec = cfg['v4r'].get('trust')
    if spec is None or guard.get('schema') != 'v4r-time-support/1':
        raise ValueError('Time-local stage requires the trust experiment profile')
    lo, hi = np.asarray(guard['lower'], float), np.asarray(guard['upper'], float)
    if (lo.shape != (len(names_units(cfg)),) or hi.shape != lo.shape or
            not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi) or
            guard['active_time_s'] not in spec['decision_times_s'] or
            guard['remaining_time_s'] != cfg['mission']['duration_s']-guard['active_time_s']):
        raise ValueError('Invalid frozen time/support guard')


def guarded_choose(stage, x, a0):
    if stage.get('decision_learning'):
        from .decision_learning import choose_stage
        choice = choose_stage(stage, x, a0)
    elif stage.get('terminal_guard'):
        from .terminal_learning import choose_terminal
        choice = choose_terminal(stage, x, a0)
    elif stage.get('hitguard'):
        from . import hitguard_learning as H
        score, _, _, hit_mean, _ = H.scores(stage['members'], x, a0, stage['beta'])
        choice = H.choose(score, hit_mean, a0, stage['margin'])
    else:
        score, _, _ = L.scores(stage['members'], x, a0, stage['beta'])
        choice = L.choose(score, a0, stage['margin'])
    return np.where(support_mask(stage['trust_guard'], x), choice, a0)


def fit_stage(labels, parent, cfg, fit_seed, active_time, *, steps=3000):
    if cfg['v4r'].get('decision_learning'):
        from .decision_learning import fit_stage as fit_decision
        return fit_decision(labels, parent, cfg, fit_seed, active_time, steps=steps)
    model = L
    if cfg['v4r'].get('terminal_guard'):
        from . import terminal_learning as model
    elif cfg['v4r'].get('hitguard'):
        from . import hitguard_learning as model
    d = model.dataset(labels, parent, cfg)
    spec = cfg['v4r']['trust']
    if len(np.unique(d['groups'])) < cfg['v4r']['min_labeled_scenarios']:
        raise ValueError('Insufficient independent scenarios for time-local stage')
    remaining = cfg['mission']['duration_s']-float(active_time)
    if not np.all(np.abs(d['X'][:, 3]-remaining) <= 1e-7):
        raise ValueError('Time-local fitting cannot mix decision boundaries')
    development, outer = L.grouped_holdout(d['groups'], fit_seed, spec['outer_fraction'])
    inner_fit, inner_valid = L.grouped_holdout(d['groups'][development], fit_seed+100000,
                                              spec['inner_fraction'])
    fitting = np.zeros(len(outer), bool); tuning = fitting.copy()
    fitting[np.flatnonzero(development)[inner_fit]] = True
    tuning[np.flatnonzero(development)[inner_valid]] = True
    x = d['X'][fitting]
    pad = spec['support_padding_std']*np.std(x, axis=0)
    guard = dict(schema='v4r-time-support/1', active_time_s=float(active_time),
                 remaining_time_s=remaining, lower=(x.min(axis=0)-pad).tolist(),
                 upper=(x.max(axis=0)+pad).tolist(),
                 fitting_groups=np.unique(d['groups'][fitting]).tolist())
    validate_guard(guard, cfg)
    members = model.fit_ensemble(d, fitting, fit_seed, cfg, steps=steps)
    stage = dict(members=members, beta=float(cfg['v4r']['score_beta']), trust_guard=guard)
    if cfg['v4r'].get('hitguard'):
        stage['hitguard'] = deepcopy(cfg['v4r']['hitguard'])
    if cfg['v4r'].get('terminal_guard'):
        stage['terminal_guard'] = deepcopy(cfg['v4r']['terminal_guard'])
    candidates = []
    for margin in cfg['v4r']['margins']:
        stage['margin'] = float(margin)
        choice = guarded_choose(stage, d['X'][tuning], d['a0'][tuning])
        metrics = L._validation_metrics(d, tuning, choice)
        if 'H' in d:
            metrics['net_hit_change'] = int(d['H'][tuning, choice].sum())
        candidates.append(dict(margin=float(margin), metrics=metrics))
    admissible = [r for r in candidates if r['metrics'].get('net_hit_change', 0) >= 0]
    if not admissible:
        # A finite bound above the largest tuning score gives a deterministic parent fallback.
        score = model.scores(stage['members'], d['X'][tuning], d['a0'][tuning], stage['beta'])[0]
        stage['margin'] = float(max(cfg['v4r']['margins']) + np.max(np.abs(score)) + 1.0)
        choice = guarded_choose(stage, d['X'][tuning], d['a0'][tuning])
        metrics = L._validation_metrics(d, tuning, choice)
        metrics['net_hit_change'] = int(d['H'][tuning, choice].sum())
        fallback = dict(margin=stage['margin'], metrics=metrics, fallback='NO_NONHARMFUL_TUNING_MARGIN')
        candidates.append(fallback)
        admissible = [fallback]
    winner = max(admissible, key=lambda r:(r['metrics']['scenario_mean_advantage'], r['margin']))
    stage['margin'] = winner['margin']
    choice = guarded_choose(stage, d['X'][outer], d['a0'][outer])
    metrics = L._validation_metrics(d, outer, choice)
    passed = metrics['scenario_mean_advantage'] > 0.0 and metrics['selected_nonparent'] > 0
    if 'H' in d:
        metrics['net_hit_change'] = int(d['H'][outer, choice].sum())
        passed = passed and metrics['net_hit_change'] >= 0 and 'fallback' not in winner
    stage.update(schema=L.SCHEMA, parent_policy_hash=parent.identity,
                 experiment_id=parent.manifest.get('experiment_id'),
                 action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                 observation_names_units=[list(r) for r in names_units(cfg)],
                 macro=deepcopy(cfg['macro']), start_rule=deepcopy(cfg['start_rule']),
                 label_continuation=cfg['v4r']['label_continuation'], reward=deepcopy(cfg['reward']),
                 label_hash=d['label_hash'], fit_seed=int(fit_seed),
                 validation=dict(groups=np.unique(d['groups'][outer]).tolist(),
                                 fitting_groups=guard['fitting_groups'],
                                 tuning_groups=np.unique(d['groups'][tuning]).tolist(),
                                 candidates=candidates, outer_metrics=metrics, passed=bool(passed),
                                 outer_used_for_margin_selection=False))
    stage['sha256'] = content_hash(stage)
    return stage


def final_decision(out, manifest, cfg, cases, evaluation):
    """Unchanged paired gates plus a descriptive, scenario-cluster uncertainty check."""
    from .stage_integrity import verify_evaluation
    from .runner import _paired_gate
    from .day_report import paired
    from target_rl.plan_identity import _write_once
    methods = verify_evaluation(out, manifest, cfg, cases, evaluation)
    candidate = methods['rl_morph_s17']
    comparisons = {}
    for name in ('legacy_morph', 'strong_pc_morph'):
        gate = _paired_gate(methods[name], candidate, cfg['v4r']['acceptance_min_gain'])
        uncertainty = paired(methods, cases, 'rl_morph_s17', name, cfg['experiment']['bootstrap'])
        comparisons[name] = dict(gate=gate, uncertainty=uncertainty,
                                 stable_positive=bool(gate['accepted'] and uncertainty['G_95pct_two_sided'][0]>0))
    decision = dict(status='SUCCESS' if all(r['stable_positive'] for r in comparisons.values()) else 'NEEDS_REVISION',
                    experiment_id=manifest['id'], independent_test_opened=True,
                    comparisons=comparisons,
                    scope='One fit seed; positive closed-loop feasibility evidence is not a completed multi-seed study')
    _write_once(out/'trust_decision.json', decision)
    return decision
