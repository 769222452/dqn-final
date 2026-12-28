"""Real no-lookahead certificates, with deliberate pool and receipt faults."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from certified_flight import certification as C
from certified_flight.build import ROOT, build_flight
from certified_flight.state import capture_state
from certified_flight.surrogate import OracleRequired
from certified_flight.truth import TruthPlant


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    path = ROOT/'configs/runtime_v4r_morph_no_lookahead.json'
    env, cert = build_flight(tmp_path_factory.mktemp('runtime'), 'integrity',
                             config=json.loads(path.read_text(encoding='utf-8')))
    env.oracle_enabled = False
    env.db.level = 0.
    return env, cert.tag


@pytest.fixture
def flight(runtime, tmp_path):
    base, tag = runtime
    env = base._candidate(base.controller)
    env.oracle_events, env.physics_events = [], []
    return env, C.Certifier(env, tmp_path/'proofs', tag)


def passing_pool(env, cert):
    action = env.cl_actions.index(.07)
    pool = cert.pool(-abs(np.asarray(env.cl_actions)-.07))
    assert pool['mask'][action] and pool['certificates'][action].status == C.PASS
    return pool, action


@pytest.mark.parametrize('fault', [
    'misassigned', 'proof_action', 'receipt_action', 'status', 'before', 'stale_state',
    'tag', 'pre', 'post', 'morph', 'fixed', 'generator', 'lookahead', 'controls', 'malformed', 'after',
    'pool_deadline', 'execution_deadline',
])
def test_invalid_pool_never_reaches_integration(flight, monkeypatch, fault):
    env, cert = flight
    pool, a = passing_pool(env, cert)
    proof = pool['certificates'][a]
    cache = deepcopy(cert.cache)
    error = C.CertificateIntegrityError
    if fault == 'misassigned':
        # Audit reproducer: assign the valid receipt for action 13 to action 14.
        a += 1
        pool['certificates'][a] = proof
        pool['mask'][a] = True
    elif fault == 'proof_action':
        proof.action += 1
    elif fault == 'receipt_action':
        proof.info['action'] += 1
    elif fault == 'status':
        proof.status = C.REJECT
    elif fault == 'before':
        proof.before['decision_index'] += 1
    elif fault == 'stale_state':
        env.previous_cl_cmd += .001
    elif fault == 'tag':
        cert.tag['label'] = 'other'
    elif fault == 'pre':
        proof.info['pre_context']['x'][2] += 1e-8
    elif fault == 'post':
        proof.info['post_context']['rate'] = 0.
    elif fault == 'morph':
        monkeypatch.setattr(env.db, 'level', .6)
    elif fault == 'fixed':
        monkeypatch.setattr(env.db, 'fixed', env.start)
    elif fault == 'generator':
        proof.info['generator']['CL_des'] += .01
    elif fault == 'lookahead':
        env.lookahead_guard = object()
        segment = dict(context=dict(CL_raw=.08))
        proof.info['lookahead'] = dict(trials=[dict(forecasts=[dict(control_sequence=[segment])])])
    elif fault == 'controls':
        proof.info['plant']['alpha'][0] += 1e-8
    elif fault == 'malformed':
        del proof.info['post_context']
    elif fault == 'after':
        proof.after['x'][0] += 1.
    elif fault == 'pool_deadline':
        pool['deadline_exceeded'] = True
        error = C.CertificationRefusal
    elif fault == 'execution_deadline':
        pool['deadline'] = -1.
        error = OracleRequired

    def unexpected(*args, **kwargs):
        pytest.fail('entered integration with an invalid proof')

    monkeypatch.setattr(env.ocp.plant, 'integrate', unexpected)
    env.truth = SimpleNamespace(integrate=unexpected)
    before = capture_state(env)
    with pytest.raises(error):
        cert.commit(pool, a)
    assert capture_state(env) == before
    assert cert.cache == cache


@pytest.mark.parametrize('fault', ['receipt', 'late_deadline'])
def test_exception_after_truth_integration_keeps_state_and_retryable_proof(flight, monkeypatch, fault):
    env, cert = flight
    env.truth = TruthPlant(env.ocp.plant, env.cfg['start_geometry'])
    env.truth.set_scenario(lambda s: 1.01, None)
    pool, a = passing_pool(env, cert)
    before, cache = capture_state(env), deepcopy(cert.cache)
    with monkeypatch.context() as m:
        if fault == 'receipt':
            def fail(audit):
                raise RuntimeError('receipt failed')
            m.setattr(C, 'compact_audit', fail)
            error, message = RuntimeError, 'receipt failed'
        else:
            ticks = iter([1., 3.])
            m.setattr(C, 'time', SimpleNamespace(perf_counter=lambda: next(ticks)))
            m.setitem(pool, 'deadline', 2.)
            error, message = OracleRequired, 'STRICT_EXECUTION_DEADLINE_EXCEEDED'
        with pytest.raises(error, match=message):
            cert.commit(pool, a)
    assert capture_state(env) == before
    assert cert.cache == cache
    reward, done, info = cert.commit(pool, a)
    assert env.t == 3 and env.decision_index == 1 and env.total_reward == reward and not done
    assert info['plant']['x'][-1] == env.x.tolist() != pool['certificates'][a].after['x']
    assert info['absolute_CL_chain_verified'] and info['actual_execution_reintegrated']
    assert not cert.cache


def test_nominal_cached_proof_and_transition_then_stale_replay(flight):
    env, cert = flight
    for _ in range(4):
        pool, a = passing_pool(env, cert)
        proof = pool['certificates'][a]
        first = cert.certify(a)
        first.info['post_context']['CL_raw'] += .01
        assert cert.certify(a) == proof
        reward, done, info = cert.commit(pool, np.int64(a))
        assert capture_state(env) == proof.after
        assert info['reward']['reward'] == reward and not done
        assert info['empirical_support'] and info['post_correction']['selected_source'] == 'NETWORK'
        with pytest.raises(C.CertificateIntegrityError):
            cert.commit(pool, a)
        assert capture_state(env) == proof.after
    assert env.last_transition_completed == 8.


@pytest.mark.parametrize('refused', [('pre',), ('post',), ('pre', 'post')])
def test_ood_provenance_is_per_head_and_corrector_uses_the_post_source(flight, monkeypatch, refused):
    env, cert = flight
    predict = env.controller.predict

    def refuse(context, head):
        if head in refused:
            raise OracleRequired('OUT_OF_DISTRIBUTION', context, head)
        return predict(context, head)

    monkeypatch.setattr(env.controller, 'predict', refuse)
    pool, a = passing_pool(env, cert)
    _, _, info = cert.commit(pool, a)
    assert info['channel'] == info['diagnostics']['fallback_type'] == 'PHYSICS_BASELINE_ON_OOD'
    assert info['executed_plan'] == 'PHYSICS_BASELINE_THEN_CORRECTOR'
    assert info['ood_physics_fallback']['baseline_heads'] == list(refused)
    correction = info['post_correction']
    assert info['empirical_support'] is correction['empirical_support'] is False
    for head in ('pre', 'post'):
        diag = info[head+'_surrogate']
        assert diag['supported'] and diag['empirical_support'] is (head not in refused)
        assert diag['source'] == ('PHYSICS_BASELINE_ON_OOD' if head in refused else 'NETWORK')
    assert not correction['correction_applied']
    assert correction['input_source'] == correction['selected_source'] == info['post_surrogate']['source']
    assert ('network_alpha_rad' in info) is ('post' not in refused)
    assert ('network_audit' in correction) is ('post' not in refused)


def test_audited_54400504_initial_post_ood_without_mocking_predictions(flight, monkeypatch):
    # Isolate the observed pre/post pair. The outer geometry-selection policy is
    # external to this package, so fix the target matching the audited controls.
    env, cert = flight
    env.x[:2] += [1808., -90.5]
    monkeypatch.setattr(env.db, 'fixed', 2023)
    pool, a = passing_pool(env, cert)
    _, _, info = cert.commit(pool, a)
    assert info['pre_surrogate']['empirical_support']
    assert info['post_surrogate']['surrogate_refusal'] == 'OUT_OF_DISTRIBUTION'
    assert info['empirical_support'] is info['post_correction']['empirical_support'] is False
    assert info['post_correction']['selected_source'] == 'PHYSICS_BASELINE_ON_OOD'
    assert 'LOOKAHEAD' not in info['executed_plan']
    assert info['plant']['alpha'] == pytest.approx([
        .09363325, .1372665, .14282556578432554, .13978377639815953, .13680687705155917, .1338930373211051,
    ], rel=0., abs=1e-12)


def test_actual_correction_retains_witness_source(flight):
    env, _ = flight
    context = env.context(env.transition, .04, 'post')
    invalid_slew = np.array([env.db.A[-1], env.db.A[0]]*3)
    result = env.post_corrector.correct(context, invalid_slew, input_source='PHYSICS_BASELINE_ON_OOD')
    diag = result.diagnostics
    assert result.accepted and diag['correction_applied']
    assert diag['input_source'] == 'PHYSICS_BASELINE_ON_OOD'
    assert diag['selected_source'] in ('EQUAL_LIFT_AUDITED_WITNESS', 'SLSQP_GRID_0.5', 'SLSQP_GRID_0.1')
