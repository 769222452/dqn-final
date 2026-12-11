"""Teacher status is explicit and cannot turn an unverified hold into supervision."""
import json
import importlib.util
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from target_rl import baselines as B
from target_rl.v4r import policy_control as P


def _pc():
    cfg = dict(predictor_corrector=dict(r_bounds=[.3, .95], strong_phases_s=[400., 800.]))
    pc = B.PredictorCorrector('pc_strong', cfg)
    env = SimpleNamespace(t=48., target=SimpleNamespace(range_km=2100., speed_mps=1100.))
    return pc, env


def test_incomplete_base_is_recorded_as_failed_hold_without_changing_plan():
    pc, env = _pc()
    before = pc.u.copy()

    def incomplete(_env, _plan):
        pc.n_predictions += 1
        pc._last_prediction_detail = dict(t_end=1137., reason='VIOLATION:mach_lo', min_margin=-.01)
        return np.array([1950., 1000.]), False, False

    pc._predict = incomplete
    detail = {}
    pc.correct(env, 4, diagnostics=detail)
    np.testing.assert_array_equal(pc.u, before)
    assert detail['status'] == 'FAILED_HOLD'
    assert detail['stop_reason'] == 'INCOMPLETE_BASE'
    assert detail['base_complete'] is False and detail['base_feasible'] is False
    assert detail['prediction_t_end'] == 1137.
    assert detail['prediction_reason'] == 'VIOLATION:mach_lo'
    assert detail['accepted_candidates'] == 0 and detail['prediction_count'] == 1
    assert pc.last_correction is detail


def test_incomplete_finite_difference_is_not_treated_as_feasible_hold():
    pc, env = _pc()
    before = pc.u.copy()

    def predict(_env, _plan):
        pc.n_predictions += 1
        pc._last_prediction_detail = dict(t_end=1200., reason='END', min_margin=.1)
        return np.array([2100., 1100.]), True, pc.n_predictions == 1

    pc._predict = predict
    detail = {}
    pc.correct(env, 1, diagnostics=detail)
    np.testing.assert_array_equal(pc.u, before)
    assert detail['status'] == 'FAILED_HOLD'
    assert detail['base_complete'] is True and detail['base_feasible'] is True
    assert detail['finite_differences_valid'] is False
    assert detail['stop_reason'] == 'INCOMPLETE_FINITE_DIFFERENCE'


def test_diagnostic_mode_preserves_original_correction_result():
    def run(diagnostic):
        pc, env = _pc()

        def predict(_env, u):
            pc.n_predictions += 1
            pc._last_prediction_detail = dict(t_end=1200., reason='END', min_margin=.1)
            return np.array([2100.+100.*(u[0]-.8), 1100.+100.*u[3]]), True, True

        pc._predict = predict
        record = {} if diagnostic else None
        result = pc.correct(env, 2, diagnostics=record)
        return result, record

    old, _ = run(False)
    diagnosed, record = run(True)
    np.testing.assert_array_equal(diagnosed, old)
    assert record['status'] in ('ACCEPTED_IMPROVEMENT', 'FEASIBLE_HOLD')


def test_collection_keeps_all_raw_labels_and_statuses(monkeypatch):
    from target_rl import plan_evidence
    from target_rl.v4r import flights

    class Env:
        t = 0.
        done = False

        def step(self, action):
            self.t += P.CYCLE
            self.done = self.t >= 2*P.CYCLE

    class Teacher:
        def __init__(self, env, model, certifier_q_margin=None):
            self.u = P.U0.copy()
            self.legacy = SimpleNamespace(u=self.u.copy())
            self.learned = None
            self.next_cycle = 0.

        def prepare(self, env, label_diagnostics=False):
            assert label_diagnostics
            self.u = self.legacy.u.copy() + (.01 if env.t == 0 else 0.)
            self.legacy.u = self.u.copy()
            self.next_cycle = env.t+P.CYCLE
            self.last_label_diagnostic = dict(status=('ACCEPTED_IMPROVEMENT' if env.t == 0 else 'FAILED_HOLD'),
                                              base_complete=env.t == 0, base_feasible=env.t == 0)

        def action(self, env):
            return 0

    monkeypatch.setattr(flights, 'new_flight', lambda *args: Env())
    monkeypatch.setattr(plan_evidence, 'flight_result', lambda *args: {})
    monkeypatch.setattr(plan_evidence, 'close_evidence', lambda *args: None)
    monkeypatch.setattr(P, 'LearnedDragController', Teacher)
    monkeypatch.setattr(P, 'observe', lambda env, learned, prev: np.r_[np.zeros(P.OBS_DIM-6), prev])
    result = P.collect_flight({'case_id': 'example'}, {}, {}, label_diagnostics=True)
    assert result['obs'].shape == (2, P.OBS_DIM)
    assert result['plans'].shape == (2, 6)
    np.testing.assert_array_equal(result['training_targets'], result['plans'])
    assert result['label_status'].tolist() == ['ACCEPTED_IMPROVEMENT', 'FAILED_HOLD']
    trace = [json.loads(v) for v in result['label_trace_json']]
    assert trace[0]['label_role'] == 'absolute_plan'
    assert trace[1]['label_role'] == 'correction'
    assert trace[1]['executable_delta'] == pytest.approx([0.]*6)
    assert trace[1]['training_target'] == result['training_targets'][1].tolist()


def test_original_accepted_teacher_plan_does_not_qualify_infeasible_clipped_target():
    """Real correct() accepts w0=.3, while the network can only learn w0=.5."""
    pc, env = _pc()
    pc.u[3] = .6
    prev = pc.u.copy()

    def nominal(_env, u):
        pc.n_predictions += 1
        pc._last_prediction_detail = dict(t_end=1200., reason='END', min_margin=.1)
        return np.array([2100., 1100.+100.*(u[3]-.3)]), bool(u[3] <= .4), True

    pc._predict = nominal
    detail = {}
    pc.correct(env, 1, diagnostics=detail)
    assert detail['status'] == 'ACCEPTED_IMPROVEMENT'
    assert pc.u[3] == pytest.approx(.3)
    detail['label_role'] = 'correction'
    detail['raw_delta'] = (pc.u-prev).tolist()
    tested = []

    def predict(_env, u, tag):
        tested.append((tag, np.asarray(u).copy()))
        return dict(endpoint=[2100., 1100.+100.*(u[3]-.3)], t_end=1200.,
                    reason='END', min_margin=.1, complete=True, feasible=bool(u[3] <= .4))

    teacher = SimpleNamespace(u=pc.u.copy(), _predict=predict)
    target = P._qualified_training_target(teacher, env, prev, detail, initial=False)
    assert target[3] == pytest.approx(.5)
    assert detail['teacher_status'] == 'ACCEPTED_IMPROVEMENT'
    assert detail['status'] == 'CLIPPED_TARGET_REJECTED'
    assert detail['clip_validation']['performed'] is True
    assert detail['clip_validation']['training_target']['feasible'] is False
    assert [name for name, _ in tested] == ['label_clipped_base', 'label_clipped_training_target']
    np.testing.assert_array_equal(tested[0][1], prev)
    np.testing.assert_array_equal(tested[1][1], target)
    obs = np.r_[np.zeros(P.OBS_DIM-6), prev]
    P.validate_label_record(obs, pc.u, target, detail['status'], detail, initial=False)
    mislabeled = json.loads(P._label_trace_json(detail))
    mislabeled['status'] = 'ACCEPTED_IMPROVEMENT'
    with pytest.raises(ValueError, match='qualification differs'):
        P.validate_label_record(obs, pc.u, target, mislabeled['status'], mislabeled, initial=False)


def test_clipped_teacher_plan_requires_nonworsening_same_state_prediction():
    _, env = _pc()
    prev = P.U0.copy()
    prev[3] = .6
    raw = prev.copy()
    raw[3] = .3
    calls = []

    def predict(_env, u, tag):
        calls.append((tag, float(u[3])))
        # Both are feasible, but the clipped w0=.5 is worse than baseline .6.
        speed = 1110. if u[3] > .55 else 1120.
        return dict(endpoint=[2100., speed], t_end=1200., reason='END',
                    min_margin=.1, complete=True, feasible=True)

    detail = dict(status='ACCEPTED_IMPROVEMENT')
    target = P._qualified_training_target(SimpleNamespace(u=raw, _predict=predict),
                                          env, prev, detail, initial=False)
    assert target[3] == pytest.approx(.5)
    assert detail['status'] == 'CLIPPED_TARGET_REJECTED'
    assert detail['clip_validation']['base']['score'] == pytest.approx(1.)
    assert detail['clip_validation']['training_target']['score'] == pytest.approx(4.)
    assert calls == [('label_clipped_base', .6),
                     ('label_clipped_training_target', pytest.approx(.5))]


def test_clipped_teacher_plan_is_trainable_only_after_its_own_feasible_prediction():
    _, env = _pc()
    prev = P.U0.copy()
    prev[3] = .6
    raw = prev.copy()
    raw[3] = .3

    def predict(_env, u, tag):
        return dict(endpoint=[2100., 1100.+100.*(u[3]-.3)], t_end=1200.,
                    reason='END', min_margin=.1, complete=True,
                    feasible=bool(u[3] <= .5+1e-12))

    detail = dict(status='ACCEPTED_IMPROVEMENT', label_role='correction',
                  raw_delta=(raw-prev).tolist())
    target = P._qualified_training_target(SimpleNamespace(u=raw, _predict=predict),
                                          env, prev, detail, initial=False)
    assert detail['status'] == 'ACCEPTED_IMPROVEMENT'
    assert detail['clip_validation']['training_target']['feasible'] is True
    obs = np.r_[np.zeros(P.OBS_DIM-6), prev]
    P.validate_label_record(obs, raw, target, detail['status'], detail, initial=False)
    falsified = json.loads(P._label_trace_json(detail))
    falsified['clip_validation']['training_target']['feasible'] = False
    with pytest.raises(ValueError, match='qualification differs'):
        P.validate_label_record(obs, raw, target, detail['status'], falsified, initial=False)


def test_unclipped_accepted_teacher_plan_keeps_original_nominal_verdict():
    _, env = _pc()
    prev = P.U0.copy()
    raw = prev.copy()
    raw[0] += .01

    def unexpected(*_args, **_kwargs):
        raise AssertionError('No new prediction is needed for an unchanged plan')

    detail = dict(status='ACCEPTED_IMPROVEMENT')
    target = P._qualified_training_target(SimpleNamespace(u=raw, _predict=unexpected),
                                          env, prev, detail, initial=False)
    np.testing.assert_array_equal(target, raw)
    assert detail['status'] == 'ACCEPTED_IMPROVEMENT'
    assert detail['clip_validation']['reason'] == 'NO_CLIPPING'


def test_status_aware_fit_masks_failed_and_nominal_candidates(monkeypatch):
    samples = []
    statuses = []
    targets = []
    for i in range(12):
        obs = np.zeros((3, P.OBS_DIM))
        obs[:, 0] = i
        obs[:, -6:] = P.U0
        plans = np.tile(P.U0, (3, 1))
        samples.append((f'ld_{80000+i}_F', obs, plans))
        last = ('ACCEPTED_IMPROVEMENT' if i % 2 else
                'CLIPPED_TARGET_REJECTED' if i % 4 == 0 else 'NOMINAL_CANDIDATE_ONLY')
        statuses.append(np.array(['FEASIBLE_HOLD', 'FAILED_HOLD', last]))
        targets.append(plans.copy())
    seen = []

    def train(x, y, vx, vy, hidden, seed, cfg):
        seen.append((len(x), len(vx)))
        assert np.isfinite(x).all() and np.isfinite(vx).all()
        return [np.zeros((P.OBS_DIM, hidden)), np.zeros(hidden),
                np.zeros((hidden, hidden)), np.zeros(hidden),
                np.zeros((hidden, 6)), np.zeros(6)], {'train_rmse':[0.]*6, 'holdout_rmse':[0.]*6}

    monkeypatch.setattr(P, '_train_head', train)
    policy = P.fit_policy(samples, {}, seed=17, label_statuses=statuses,
                          training_targets=targets)
    assert policy['schema'] == P.STATUS_SCHEMA
    assert seen[0] == (9, 3)  # all first-cycle plans remain valid
    assert seen[1][0]+seen[1][1] == 6  # only accepted correction labels train
    counts = policy['label_training']['raw_status_counts']
    assert counts['FAILED_HOLD'] == 12
    assert counts['ACCEPTED_IMPROVEMENT'] == 6
    assert counts['NOMINAL_CANDIDATE_ONLY'] == counts['CLIPPED_TARGET_REJECTED'] == 3
    assert policy['n_plans'] == 36  # raw denominator is retained


def test_unknown_label_status_fails_closed():
    obs = np.zeros((2, P.OBS_DIM))
    plans = np.tile(P.U0, (2, 1))
    samples = [(f'ld_{80000+i}_F', obs, plans) for i in range(8)]
    statuses = [np.array(['FEASIBLE_HOLD', 'CERTIFIED_RECOVERY']) for _ in samples]
    with pytest.raises(ValueError, match='Unknown'):
        P.fit_policy(samples, {}, label_statuses=statuses,
                     training_targets=[plans.copy() for _ in samples])


def test_status_aware_fit_requires_and_uses_the_exact_validated_target(monkeypatch):
    samples, statuses, targets = [], [], []
    for i in range(12):
        obs = np.zeros((2, P.OBS_DIM))
        obs[:, 0] = i
        obs[:, -6:] = P.U0
        raw = np.tile(P.U0, (2, 1))
        raw[1, 3] = .3
        samples.append((f'ld_{80000+i}_F', obs, raw))
        statuses.append(np.array(['FEASIBLE_HOLD', 'CLIPPED_TARGET_REJECTED']))
        actual = raw.copy()
        actual[1, 3] = .3  # DELTA from previous w0=0 is .1; actual must be .1.
        targets.append(actual)
    with pytest.raises(ValueError, match='requires the validated'):
        P.fit_policy(samples, {}, label_statuses=statuses)
    with pytest.raises(ValueError, match='actual clipped'):
        P.fit_policy(samples, {}, label_statuses=statuses, training_targets=targets)
    for target in targets:
        target[1, 3] = .1
    # Every correction is rejected; there is no valid correction supervision.
    with pytest.raises(ValueError, match='No trainable teacher labels for policy head 1'):
        P.fit_policy(samples, {}, label_statuses=statuses, training_targets=targets)


def test_nominal_recovery_teacher_cannot_be_unvalidated_flight_actor():
    with pytest.raises(ValueError, match='cannot act before certified paired'):
        P.collect_flight({'case_id': 'example'}, {}, {}, recovery_teacher=True)


def test_nonfinite_nominal_failure_is_kept_as_strict_json_evidence():
    diagnostic = dict(status='FAILED_HOLD', prediction_min_margin=float('inf'),
                      recovery=dict(tested=[dict(min_margin=float('nan'))]))
    trace = json.loads(P._label_trace_json(diagnostic), parse_constant=lambda _: 1/0)
    assert trace['status'] == 'FAILED_HOLD'
    assert trace['prediction_min_margin'] is None
    assert trace['recovery']['tested'][0]['min_margin'] is None
    assert trace['nonfinite_fields'] == ['prediction_min_margin',
                                         'recovery.tested[0].min_margin']


def test_new_collection_job_persists_status_and_trace_without_pickle(tmp_path, monkeypatch):
    from target_rl import config
    spec = importlib.util.spec_from_file_location('v4r_learned_drag',
                                                   Path(__file__).resolve().parents[1]/'scripts/v4r_learned_drag.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.setattr(config, 'load', lambda: {})
    monkeypatch.setattr(driver, '_load_model', lambda *args: {})
    monkeypatch.setattr(P, 'collect_flight', lambda *args, **kwargs: dict(
        result=dict(hit=False, G=-4., dD_km=-200., dV_mps=-60.,
                    failure_category='CERTIFICATION_REJECTED'), actor='policy',
        obs=np.zeros((2, P.OBS_DIM)), plans=np.tile(P.U0, (2, 1)), max_plan_gap=None,
        training_targets=np.tile(P.U0, (2, 1)),
        label_status=np.array(['FEASIBLE_HOLD', 'NOMINAL_CANDIDATE_ONLY']),
        label_trace_json=np.array([json.dumps({'status': 'FEASIBLE_HOLD'}),
                                   json.dumps({'status': 'NOMINAL_CANDIDATE_ONLY'})])))
    case = dict(case_id='ld_80000_F')
    files = {'drag_model': {'file_sha256': 'unused'}, 'policy': {'file_sha256': 'unused'}}
    row = driver._collect_job((case, str(tmp_path), 'model.json', .05, 'policy.json', files,
                               dict(label_diagnostics=True, recovery_teacher=True)))
    assert row['label_status_counts'] == {'FEASIBLE_HOLD': 1, 'NOMINAL_CANDIDATE_ONLY': 1}
    assert row['n_plans'] == 2 and row['category'] == 'CERTIFICATION_REJECTED'
    with np.load(tmp_path/'ld_80000_F.npz', allow_pickle=False) as data:
        assert set(data.files) == {'obs', 'plans', 'label_status', 'label_trace_json',
                                   'training_targets'}
        assert data['label_status'].dtype.kind == 'U'
        assert [json.loads(s)['status'] for s in data['label_trace_json']] == \
            ['FEASIBLE_HOLD', 'NOMINAL_CANDIDATE_ONLY']


def test_old_collection_job_keeps_the_two_array_layout(tmp_path, monkeypatch):
    from target_rl import config
    spec = importlib.util.spec_from_file_location('v4r_learned_drag_legacy',
                                                   Path(__file__).resolve().parents[1]/'scripts/v4r_learned_drag.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.setattr(config, 'load', lambda: {})
    monkeypatch.setattr(driver, '_load_model', lambda *args: {})
    monkeypatch.setattr(P, 'collect_flight', lambda *args: dict(
        result=dict(hit=True, G=1., dD_km=0., dV_mps=0., failure_category='COMPLETED_HIT'),
        actor='planner', obs=np.zeros((2, P.OBS_DIM)), plans=np.tile(P.U0, (2, 1)),
        max_plan_gap=None))
    row = driver._collect_job((dict(case_id='ld_80000_F'), str(tmp_path), 'model.json', .05,
                               None, {'drag_model': {'file_sha256': 'unused'}}))
    assert 'label_status_counts' not in row
    with np.load(tmp_path/'ld_80000_F.npz', allow_pickle=False) as data:
        assert set(data.files) == {'obs', 'plans'}


def test_train_policy_requires_status_schema_and_checks_trace_before_fit(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('v4r_learned_drag_status',
                                                   Path(__file__).resolve().parents[1]/'scripts/v4r_learned_drag.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.setattr(driver, '_load_model', lambda *args: {'sha256': 'drag'})
    monkeypatch.setattr(driver, 'verify_collection_index', lambda *args: 'BOUND_AT_OPENING')
    observed = []

    def fit(samples, model, **kwargs):
        observed.append((samples, kwargs['label_statuses'], kwargs['training_targets']))
        return dict(schema=P.STATUS_SCHEMA, n_flights=len(samples), n_plans=sum(len(x[2]) for x in samples),
                    sha256='test', plan_diagnostics=dict(train_rmse=[0.], holdout_rmse=[0.]),
                    correction_diagnostics=dict(train_rmse=[0.], holdout_rmse=[0.]))

    monkeypatch.setattr(P, 'fit_policy', fit)
    collection = tmp_path/'collection'
    collection.mkdir()
    case = 'ld_80000_F'
    traces = [dict(status='FEASIBLE_HOLD', teacher_status='FEASIBLE_HOLD',
                   training_target=P.U0.tolist(), raw_delta=[0.]*6,
                   label_role='absolute_plan', executable_delta=None,
                   clip_validation=dict(performed=False, reason='ABSOLUTE_PLAN_NO_DELTA')),
              dict(status='NOMINAL_CANDIDATE_ONLY', teacher_status='NOMINAL_CANDIDATE_ONLY',
                   training_target=P.U0.tolist(), raw_delta=[0.]*6,
                   label_role='correction', executable_delta=[0.]*6,
                   clip_validation=dict(performed=False, reason='NO_CLIPPING'))]
    obs = np.zeros((2, P.OBS_DIM))
    obs[:, -6:] = P.U0
    np.savez(collection/(case+'.npz'), obs=obs, plans=np.tile(P.U0, (2, 1)),
             training_targets=np.tile(P.U0, (2, 1)),
             label_status=np.array(['FEASIBLE_HOLD', 'NOMINAL_CANDIDATE_ONLY']),
             label_trace_json=np.array([json.dumps(t) for t in traces]))
    digest = hashlib.sha256((collection/(case+'.npz')).read_bytes()).hexdigest()
    index = dict(schema='v4r-mbrl-plan-data/4', planner=dict(drag_model_sha256='drag',
                 certifier_q_margin=.05), seeds=[80000, 80000], source={}, actor={},
                 flights=[dict(case=case, sha256=digest, label_status_counts={'FEASIBLE_HOLD': 1,
                            'NOMINAL_CANDIDATE_ONLY': 1})])
    (collection/'index.json').write_text(json.dumps(index))
    args = SimpleNamespace(out=str(tmp_path/'student.json'), model='model.json', data=[str(collection)],
                           certifier_q_margin=.05, hidden=48, fit_seed=17,
                           allow_repeat_scenarios=False, respect_label_status=False)
    with pytest.raises(ValueError, match='requires only /4'):
        driver.train_policy(args)
    index['schema'] = 'v4r-mbrl-plan-data/3'
    (collection/'index.json').write_text(json.dumps(index))
    with pytest.raises(ValueError, match='/3 is audit-only'):
        driver.train_policy(args)
    index['schema'] = 'v4r-mbrl-plan-data/4'
    (collection/'index.json').write_text(json.dumps(index))
    args.respect_label_status = True
    driver.train_policy(args)
    assert len(observed) == 1
    assert observed[0][1][0].tolist() == ['FEASIBLE_HOLD', 'NOMINAL_CANDIDATE_ONLY']
    np.testing.assert_array_equal(observed[0][2][0], np.tile(P.U0, (2, 1)))
    assert json.loads(Path(args.out).read_text())['schema'] == P.STATUS_SCHEMA

    # A different status in the trace is rejected even when the NPZ digest was
    # correctly rebound into a newly constructed collection index.
    args.out = str(tmp_path/'rejected.json')
    traces[1]['status'] = 'FAILED_HOLD'
    np.savez(collection/(case+'.npz'), obs=obs, plans=np.tile(P.U0, (2, 1)),
             training_targets=np.tile(P.U0, (2, 1)),
             label_status=np.array(['FEASIBLE_HOLD', 'NOMINAL_CANDIDATE_ONLY']),
             label_trace_json=np.array([json.dumps(t) for t in traces]))
    index['flights'][0]['sha256'] = hashlib.sha256((collection/(case+'.npz')).read_bytes()).hexdigest()
    (collection/'index.json').write_text(json.dumps(index))
    with pytest.raises(ValueError, match='trace, status and training target'):
        driver.train_policy(args)
