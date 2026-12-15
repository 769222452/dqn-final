"""Controls, scenario separation and evidence regression tests. No cloud artifacts."""
from copy import deepcopy
from types import SimpleNamespace
import pytest

from target_rl import config
from target_rl.v4r import paired_design as D, policy_control as pc
from target_rl.v4r.paired_evidence import _check_event_counts
from experiments.v4r.paired_review_20261215.controls import arm_permissions, validate_log
from experiments.v4r.paired_review_20261215.audit import error_class, endpoints, describe


@pytest.fixture(scope='module')
def cfg():
    return config.load(config.ROOT/'configs/v4r_decision_restart_s23.yaml')


def test_design_split_balance_and_replay(cfg):
    a, ax = D.design(cfg, D.TRAIN[17], 'collect')
    b, bx = D.design(cfg, D.DEV, 'evaluate')
    assert D.design(cfg, D.TRAIN[17], 'collect') == (a, ax)
    for seq, info in [(a, ax), (b, bx)]:
        assert len(seq) == 800
        assert all(row['n'] == 400 and row['occupied_cells'] > 1 for row in info['coverage'].values())
        for x, y in zip(seq[::2], seq[1::2]):
            assert x['scenario'] == y['scenario']
            assert x['scenario_id'] == y['scenario_id']
    assert not ({c['scenario_id'] for c in a} & {c['scenario_id'] for c in b})
    assert len({(c['target']['range_km'],c['target']['speed_mps']) for c in a+b}) == 1600
    with pytest.raises(ValueError):
        D.verify_repeat({'fit_identity': {'target_design': ax}}, bx)
    with pytest.raises(ValueError):
        D.verify_repeat({'fit_identity': {'target_design': ax}}, None)


@pytest.mark.parametrize('seeds,stage', [(D.DEV,'collect'),(D.TRAIN[17],'evaluate'),
                                         ((91000,91799),'evaluate'),((120000,124999),'collect')])
def test_reject_mixed_splits(cfg, seeds, stage):
    with pytest.raises(ValueError):
        D.design(cfg, seeds, stage)


def test_narrow_distribution_is_detected(cfg):
    cases = [dict(case_id='ld_1_'+s, target=dict(range_km=2100.,speed_mps=1080.)) for s in 'FM']
    with pytest.raises(ValueError, match='tolerance'):
        D.coverage(cases, cfg)


def test_controller_enforces_lock_before_any_plant_access(monkeypatch):
    locked = dict(fit_identity=dict(geometry_lock='F8D_01351'))
    monkeypatch.setattr(pc, 'verify_policy', lambda m:m)
    with pytest.raises(ValueError, match='locked flight'):
        pc.PolicyController(SimpleNamespace(morph=True), locked)
    assert not arm_permissions(locked, 'locked')
    for mode in ('zero_request','free'):
        assert arm_permissions({'fit_identity':{}}, mode)
        with pytest.raises(ValueError):
            arm_permissions(locked, mode)
    with pytest.raises(ValueError):
        arm_permissions(locked, 'best_of_pair')


@pytest.mark.parametrize('key,value', [('oracle_accepted',2), ('attempted_certificates',-1),
                                      ('certificate_passes',5), ('channels',{}), ('committed_steps',0)])
def test_impossible_event_counts(key, value):
    row = {'channels':{'FAST_APPROXIMATE':1}}
    st = dict(attempted_certificates=4, certificate_passes=1, nominal_audit_rejections=2,
              committed_steps=1, oracle_attempts=1, oracle_accepted=0, channels=row['channels'])
    _check_event_counts(row, st)  # one UNKNOWN is legitimate
    with pytest.raises(ValueError):
        _check_event_counts(row, dict(st, **{key:value}))


def test_refusal_has_no_commit_and_lock_is_physical():
    u = [.8,.8,.8,0.,0.,0.]
    s = dict(t=0,end=0,requested_w=0.,source=1,target=1,switches=0,committed=False,
             channel=None,certified_index=None,certified_cl=None)
    x = dict(row={'evidence_stats':{'attempted_steps':1,'committed_steps':0}},start=1,
             plans=[dict(retained=u)], states=[[0.]*4], certified_cl_values=[.02], mode='locked',
             requests=[dict(t=0,morph=False,cycle=1,retained=u,requested_w=0.)], execution=[s])
    validate_log(x)
    for update in (dict(target=2),dict(certified_index=0),dict(certified_cl=.02),dict(end=3)):
        y=deepcopy(x)
        y['execution'][0].update(update)
        with pytest.raises(ValueError):
            validate_log(y)


def test_at_horizon_violation_is_neither_hit_nor_completed_miss():
    r = dict(complete=False, at_horizon=True, failure_category='PHYSICAL_CONSTRAINT_VIOLATION',
             violated_constraints=['mach_lower'], ocp_pre=0, ocp_post=0, ocp_attempts=0, ocp_accepted=0,
             hit=False, channels={}, n_switches=0, zero_level_switches=0)
    assert error_class(r) == r['failure_category']
    stats = describe([r])
    assert stats['noncompleted'] == 1 and not stats['ended_before_horizon']
    with pytest.raises(ValueError):
        endpoints([r])
    assert error_class(dict(complete=True,dD_km=-5.,dV_mps=25.)) == 'ok/ok'
    assert error_class(dict(complete=True,dD_km=-5.1,dV_mps=-25.1)) == 'short/slow'


def test_timing_preserves_legacy_reproduction_and_counts_real_early_exits():
    from target_rl.v4r.paired_evidence import timing_and_events
    r = dict(t_end=1200., failure_category="PHYSICAL_CONSTRAINT_VIOLATION",
             physical_violation=True, controller={}, wall_s=9.,
             evidence_stats=dict(nominal_audit_rejections=0,oracle_attempts=0))
    rows = [r, dict(r, t_end=1170.,wall_s=7.)]
    assert timing_and_events(rows)['early_terminated_flights']==2  # old report only
    current = timing_and_events(rows,duration_s=1200.)
    assert current['early_terminated_flights']==current['failures_at_horizon']==1
    assert current['noncompleted_flights']==2 and current['early_terminated_flight_wall_s']==7.


def test_design_opt_in_requires_bound_training_labels(monkeypatch,cfg):
    from scripts import v4r_learned_drag as driver
    monkeypatch.setattr(config,'load',lambda:cfg)
    args=SimpleNamespace(seeds=D.TRAIN[17],paired_cells=True)
    with pytest.raises(ValueError,match='label-diagnostics'):
        driver._stage_cases(args,'collect')
    args.label_diagnostics=True
    cases, binding=driver._stage_cases(args,'collect')
    assert binding['fit_seed']==17 and cases[0]['case_id']=='ld_130000_F'
    args.seeds=D.DEV
    _, dev=driver._stage_cases(args,'evaluate')
    assert dev['split']=='development'
    args.development_reuse=True
    with pytest.raises(ValueError,match='fresh development'):
        driver._stage_cases(args,'evaluate')
