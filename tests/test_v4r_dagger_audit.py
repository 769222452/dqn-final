"""Offline checks only. No rollout, optimizer, or held-out experiment input."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from target_rl.plan_identity import content_hash
from target_rl.v4r import drag_residual as drag
from target_rl.v4r import policy_control as policy


HERE = Path(__file__).resolve().parents[1]/'experiments/v4r/full_dagger_convergence_20261210'


def _module(name):
    spec = importlib.util.spec_from_file_location(f'audit_{name}', HERE/f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


assess = _module('convergence').assess
OLD = json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))['convergence']
STRICT = dict(OLD, rule='development_guard_v2', max_development_gap=.02,
              max_development_span=.04, max_development_slope=.005)


def _history(rates):
    return [dict(generation=i, development_hit_rate=r,
                 normalized_policy_difference=.01, internal_validation_error=.1)
            for i, r in enumerate(rates, 1)]


@pytest.mark.parametrize('rates,metric', [
    ([.9-i*.08 for i in range(10)], 'development_slope'),
    ([.5, .9]*6, 'development_span'),
    ([.9]+[.6]*10, 'development_gap'),
    ([.75-i*.006 for i in range(10)], 'development_slope'),
])
def test_legacy_decision_preserved_but_guard_catches_instability(rates, metric):
    rows = _history(rates)
    old = assess(rows, OLD, 8, 30)
    assert old['status'] == 'EMPIRICALLY_STABLE'
    assert 'rule' not in old and metric not in old['windows'][-1]
    new = assess(rows, STRICT, 8, 30)
    assert new['status'] == 'UNSTABLE'
    assert new['rule'] == 'development_guard_v2'
    assert not new['windows'][-1]['development_guard_passed']
    assert abs(new['windows'][-1][metric]) > 0


def test_guard_uses_minimum_streak_and_cap():
    rows = _history([.75]*8)
    assert assess(rows[:7], STRICT, 8, 30)['status'] == 'INSUFFICIENT_EVIDENCE'
    assert assess(rows, STRICT, 8, 30)['status'] == 'EMPIRICALLY_STABLE'
    assert assess(_history([.5, .9]*4), STRICT, 8, 8)['status'] == 'MAX_GENERATIONS_REACHED'
    assert assess(_history([.5]+[.8]*7), STRICT, 8, 30)['stable_window_streak'] == 2


@pytest.mark.parametrize('value', [True, float('nan'), float('inf'), -1., 1.01])
def test_guard_rejects_invalid_inputs(value):
    rows = _history([.75]*8)
    with pytest.raises(ValueError, match='development_hit_rate'):
        assess(_history([value]), STRICT, 8, 30)
    with pytest.raises(ValueError, match='max_development_slope'):
        assess(rows, dict(STRICT, max_development_slope=value), 8, 30)
    with pytest.raises(ValueError, match='unknown convergence rule'):
        assess(rows, dict(STRICT, rule='typo'), 8, 30)


def test_seed_counts_and_missing_sample_sd():
    plots = _module('plots')
    histories = {'17': _history([.5, .7, .8]), '23': _history([.6, .7])}
    stats = plots.seed_statistics(histories)
    assert [r['n_seeds'] for r in stats] == [2, 2, 1]
    assert stats[0]['mean'] == pytest.approx(.55)
    assert stats[0]['sd'] == pytest.approx(np.std([.5, .6], ddof=1))
    assert stats[1]['sd'] == 0.0
    assert stats[2]['sd'] is None
    fig = plots.development_mean_figure(histories)
    try:
        fig.canvas.draw()
        assert [v.get_text() for v in fig.axes[1].texts] == ['2', '2', '1']
        assert [c.has_yerr for c in fig.axes[0].containers] == [True, False]
    finally:
        plots.plt.close(fig)


def _model():
    head = [a.tolist() for a in policy.init(np.random.default_rng(11), (policy.OBS_DIM, 2, 2, 6))]
    zeros = [0.]*len(drag.BASIS_NAMES)
    teacher = dict(schema=drag.SCHEMA, basis=list(drag.BASIS_NAMES),
                   h=dict(beta=zeros), g=dict(beta=zeros), scale_bounds=[.5, 2.],
                   log_clip=.7, prior_log_scale=0.)
    teacher['sha256'] = content_hash(teacher)
    return dict(schema=policy.SCHEMA, hidden=2, plan_head=head, correction_head=head,
                obs_mean=[0.]*30, obs_std=[1.]*30, certifier_q_margin=.05,
                bounds=[[.3]*3+[0.]*3, [.95]*3+[1.]*3], delta=policy.DELTA.tolist(),
                phases=[400., 800.], cycle_s=48., drag_model=teacher)


@pytest.mark.parametrize('field,value', [
    ('obs_std', [0.]+[1.]*29), ('obs_std', [-1.]*30), ('obs_std', [1.]*31),
    ('obs_mean', [0.]*29), ('obs_mean', [float('nan')]*30), ('hidden', True),
    ('plan_head', []), ('correction_head', [[1.]]*6), ('cycle_s', 1.),
    ('phases', [1., 2.]), ('delta', [1.]*6), ('bounds', [[1.]*6]*2),
    ('certifier_q_margin', True), ('certifier_q_margin', float('inf')),
])
def test_rehashed_policy_with_invalid_structure_is_rejected(field, value):
    model = _model()
    model[field] = value
    model['sha256'] = content_hash(model)
    with pytest.raises(ValueError):
        policy.verify_policy(model)


def test_archived_model_verification_avoids_implicit_config(monkeypatch):
    model = _model()
    model['sha256'] = content_hash(model)
    monkeypatch.setattr(policy.config, 'load', lambda: pytest.fail('implicit config load'))
    assert policy.verify_policy(model) is model
    with pytest.raises(ValueError, match='bounds'):
        policy.verify_policy(model, cfg=dict(predictor_corrector=dict(r_bounds=[.4, .95])))


def test_legacy_counts_keep_repeated_visits_and_skip_short_flights():
    model = dict(schema=policy.SCHEMA, n_flights=4, n_plans=11,
                 fit_identity=dict(repeated_scenarios=True), holdout_scenarios=['ld_2'],
                 fit_cases=[f'r{i}_ld_{j}_F' for i in range(2) for j in (1, 2)])
    indices = [dict(flights=[dict(case='ld_1_F', n_plans=2+i),
                             dict(case='ld_2_F', n_plans=3),
                             dict(case='ld_3_F', n_plans=1)]) for i in range(2)]
    with pytest.raises(ValueError, match='original collection'):
        policy.policy_fit_counts(model)
    assert policy.policy_fit_counts(model, indices) == dict(
        total_flights=4, total_plans=11, fitted_flights=2, fitted_plans=5,
        holdout_flights=2, holdout_plans=6, excluded_flights=0, excluded_plans=0)
    with pytest.raises(ValueError, match='incomplete'):
        policy.policy_fit_counts(model, indices[:1])
    indices[1]['flights'][1]['case'] = 'ld_1_F'
    with pytest.raises(ValueError, match='duplicate'):
        policy.policy_fit_counts(model, indices)


def test_status_counts_follow_actual_fold_selection(monkeypatch):
    samples, statuses, targets, flights = [], [], [], []
    for i in range(12):
        name = f'ld_{i}_F'
        x = np.zeros((3, policy.OBS_DIM))
        x[:, -6:] = policy.U0
        y = np.tile(policy.U0, (3, 1))
        status = ['FEASIBLE_HOLD', 'FAILED_HOLD', 'ACCEPTED_IMPROVEMENT'] if i else ['FAILED_HOLD']*3
        samples.append((name, x, y))
        statuses.append(np.array(status))
        targets.append(y.copy())
        flights.append(dict(case=name, n_plans=3,
                            label_status_counts={s: status.count(s) for s in set(status)}))
    seen = []

    def record_sizes(x, y, vx, vy, *args):
        seen.append((len(x), len(vx)))
        return [], {}

    monkeypatch.setattr(policy, '_train_head', record_sizes)
    fitted = policy.fit_policy(samples, {}, seed=17, label_statuses=statuses, training_targets=targets)
    counts = policy.policy_fit_counts(fitted)
    assert counts == policy.policy_fit_counts(fitted, [dict(flights=flights)])
    assert counts['fitted_plans'] == sum(s[0] for s in seen)
    assert counts['holdout_plans'] == sum(s[1] for s in seen)
    assert counts['excluded_plans'] == 14 and counts['total_plans'] == 36
    assert counts['excluded_flights'] == 1 and counts['total_flights'] == 12
    assert counts['fitted_flights'] + counts['holdout_flights'] == 11
    fitted['fit_counts']['fitted_plans'] -= 1
    with pytest.raises(ValueError, match='denominator'):
        policy.policy_fit_counts(fitted)
