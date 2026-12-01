"""Exact branch state, non-invasive hooks, and failure semantics (no flights)."""
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from target_rl import plan_evidence as E


def fake_flight():
    from certified_flight.transition import Transition
    from target_rl.scenario import Scenario, Target
    e = E.RecordedChainFlight.__new__(E.RecordedChainFlight)
    e.x = [43000., 2200., -.01, 650000.]
    e.t, e.s0, e.kg, e.morph, e.phys = 300., 0., 1., True, False
    e.sc, e.target = Scenario('L2', 1100, 17., 3., 1.02, .97), Target('t', 2100., 1400.)
    e.field = SimpleNamespace(s=np.array([0., 5000.]), k=[1., 1.03], n=2)
    e.w = {'compiled': object()}
    e.est = SimpleNamespace(num=[2.1, 1.8], den=[2., 2.], forget=.97)
    e.chain_state = dict(x=np.array(e.x), alpha=.05, t=300., done=False,
                         transition=Transition(2, 8, 297., 8.), total_reward=.3, switches=4,
                         previous_cl_raw=.03, previous_cl_cmd=.03, previous_cl_actual=.028,
                         history_valid=True, decision_index=100, last_transition_completed=290., last_outcome='INCOMPLETE')
    e.done = e.failed = False
    e.reason = e.G = None
    e.cl_t, e.w_cur = .025, .6
    e.plant_cfg = {'morph_effect': .6, 'extra_drag': .2, 'lift_error': -.05}
    e.pred = np.array([2150., 1415.])
    e.last_pred_t, e.pred_valid, e.npred, e.pred_t_end = 288., True, 7, 1200.
    e.trace = e.record = None
    e.channels = {'FAST_APPROXIMATE': 100}
    e.info = {'details': {'a': [1, 2]}}
    e._evidence = None
    e._evidence_stats = E.empty_stats()
    e._evidence_stats['minimum_margins']['dynamic_pressure'] = .15
    e._evidence_exception = None
    return e


def test_snapshot_restore_retains_transition_estimator_predictor_and_hidden_field(monkeypatch):
    e = fake_flight()
    state = E.snapshot_flight(e)
    # Pass through JSON, as the real restart/cache does.
    state = json.loads(json.dumps(state, allow_nan=False))
    monkeypatch.setattr(E.config, 'load', lambda: {'guidance': {'kind': 'chain'}, 'chain': {'true_ocp_fallback': True}})
    monkeypatch.setattr(E.F, 'world', lambda _: e.w)
    monkeypatch.setattr(E, 'core', lambda _: None)
    restored = E.restore_flight(state)
    assert E.snapshot_flight(restored) == state
    assert restored.chain_state['transition'].fraction(300.) == 3/8
    restored.est.num[0] = 50
    restored.chain_state['transition'].target = 99
    restored.field.k[1] = 4
    assert e.est.num[0] == 2.1 and e.chain_state['transition'].target == 8 and e.field.k[1] == 1.03


def test_fork_separates_mutable_controller_and_diagnostic_state():
    e = fake_flight()
    child = E.fork_flight(e)
    assert E.snapshot_flight(child) == E.snapshot_flight(e)
    child.chain_state['x'][0] = -1
    child.est.den[0] = 100
    child.info['details']['a'].append(9)
    child._evidence_stats['minimum_margins']['dynamic_pressure'] = -1
    assert e.chain_state['x'][0] == 43000
    assert e.est.den[0] == 2.
    assert e.info['details']['a'] == [1, 2]
    assert e._evidence_stats['minimum_margins']['dynamic_pressure'] == .15


def test_truth_cache_identity_changes_with_hidden_field_or_bias_not_policy_command():
    e = fake_flight()
    key = E.truth_identity(e)
    child = e.fork()
    child.cl_t += .005
    assert E.truth_identity(child) == key
    # Forked fields are read-only in flight; use an independent test copy to
    # verify the proof key, without changing the parent's hidden field.
    from copy import deepcopy
    child.field = deepcopy(e.field)
    child.field.k[1] += .01
    assert E.truth_identity(child) != key
    assert e.field.k[1] == 1.03 and E.truth_identity(e) == key
    child.field = e.field
    child.plant_cfg = dict(e.plant_cfg, extra_drag=.25)
    assert E.truth_identity(child) != key


@pytest.mark.parametrize('reason,category', [
    ('NOT_CERTIFIED', 'CERTIFICATION_REJECTED'),
    ('OUT_OF_DOMAIN:DomainExit', 'AERODYNAMIC_MODEL_DOMAIN_EXIT'),
    ('EXECUTION_REFUSED:CERTIFICATE_EXECUTION_AUDIT_REJECTED', 'EXECUTION_REJECTED'),
    ('TRUTH_VIOLATION', 'PHYSICAL_CONSTRAINT_VIOLATION'),
])
def test_failure_categories_do_not_equate_certification_refusal_with_physical_violation(reason, category):
    result = E.classify_failure(dict(reason=reason, failed=True, feasible=False))
    assert result['failure_category'] == category
    assert result['physical_violation'] == (reason == 'TRUTH_VIOLATION')
    assert result['total_failure']


def test_normal_miss_and_incomplete_are_not_flight_failures():
    for hit, category in [(True, 'COMPLETED_HIT'), (False, 'COMPLETED_MISS')]:
        r = E.classify_failure(dict(reason='END', failed=False, hit=hit))
        assert r['failure_category'] == category and not r['total_failure']
    r = E.classify_failure(dict(reason=None, failed=False, hit=False))
    assert r['failure_category'] == 'INCOMPLETE' and not r['total_failure']


def test_rejected_nominal_audit_is_not_counted_as_an_executed_violation():
    stats = E.empty_stats()
    rec = dict(wall_s=.2, certificates=[dict(status='VERIFIED_REJECT', failure={'reason': 'DENSE_AUDIT_REJECTED'})],
               oracle_events=[], physics_events=[], execution=None)
    E.accumulate(stats, rec)
    assert stats['nominal_audit_rejections'] == 1
    assert stats['committed_steps'] == 0 and stats['actual_truth_violation_steps'] == 0


def test_observation_hooks_preserve_returns_and_restore_after_exception(monkeypatch):
    from certified_flight import certification as C
    original_audit = C.audit_controls
    proof = object()
    c = SimpleNamespace(certify=lambda a: proof, _execute=lambda p, a: (1., False, {'x': 3}, {'x': 4}))
    env = SimpleNamespace(event_sink=None, artifact_sink=None)
    old_certify, old_execute = c.certify, c._execute
    with pytest.raises(RuntimeError, match='sentinel'):
        with E._observe_certification(dict(certifier=c, env=env)) as data:
            assert c.certify(2) is proof
            r = c._execute({'key': 'k'}, 2)
            assert r == (1., False, {'x': 3}, {'x': 4})
            assert data['execution']['truth_rollout'] is r[3]
            raise RuntimeError('sentinel')
    assert c.certify is old_certify and c._execute is old_execute
    assert C.audit_controls is original_audit
    assert env.event_sink is None and env.artifact_sink is None


def test_evidence_is_readable_retains_nonfinite_and_never_overwrites(tmp_path):
    p = tmp_path/'flight.jsonl.gz'
    log = E.EvidenceWriter(p, {'metadata': {'case': 3}})
    log.write({'kind': 'diagnostic', 'value': float('nan')})
    log.close({'failure_category': 'NUMERICAL_FAILURE'})
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    assert rows[1]['value'] == 'NaN' and rows[-1]['failure_category'] == 'NUMERICAL_FAILURE'
    with pytest.raises(FileExistsError):
        E.EvidenceWriter(p, {})
