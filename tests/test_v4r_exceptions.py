"""Real certified-chain fault injection: program faults must never become returns."""

from copy import deepcopy
from types import SimpleNamespace
import time

import pytest
import numpy as np

from target_rl import config, flight as F
from target_rl.chain import core
from target_rl.plan_evidence import RecordedChainFlight
from target_rl.scenario import Target, scenario
from certified_flight.aero import DomainExit
from certified_flight.certification import CertificateIntegrityError, CertificationRefusal
from certified_flight.surrogate import (CheckedSurrogate, OracleRequired,
                                        PhysicalBaseline, SurrogateIntegrityError,
                                        SurrogateNumericalError, SurrogateUnavailable)


@pytest.fixture
def v4r(monkeypatch):
    monkeypatch.setenv('TARGET_RL_CONFIG', 'configs/v4r_full.yaml')
    config.load.cache_clear()
    yield config.load()
    config.load.cache_clear()


def _flight():
    return RecordedChainFlight(scenario('L2', 21000),
                               Target('fault_canary', 2100., 1400.), True)


@pytest.mark.parametrize('fault', [ValueError('unexpected table shape'),
                                    FloatingPointError('nonfinite solver state')])
def test_pool_program_fault_propagates_without_scored_return(v4r, monkeypatch, fault):
    flight = _flight()
    cert = core(False)['certifier']

    def corrupt_pool(preference):
        raise fault

    monkeypatch.setattr(cert, 'pool', corrupt_pool)
    with pytest.raises(type(fault), match=str(fault)):
        flight.step(F.encode(2, 0, True))
    assert flight.G is None and not flight.done
    assert flight._evidence_exception['type'] == type(fault).__name__


def test_fixed_shape_range_program_fault_is_not_silently_ignored(v4r, monkeypatch):
    flight = RecordedChainFlight(scenario('L2', 21000),
                                 Target('fixed_fault_canary', 2100., 1400.), False)
    db = core(False)['env'].db
    monkeypatch.setattr(db, 'fixed_cl_range',
                        lambda *args: (_ for _ in ()).throw(ValueError('corrupt CL bounds')))
    with pytest.raises(ValueError, match='corrupt CL bounds'):
        flight.step(F.encode(2, 0, False))
    assert flight.G is None and not flight.done


@pytest.mark.parametrize('kind,expected', [
    ('endpoint', 'Certified endpoint no longer matches exact dynamics'),
    ('reward', 'Certificate reward mismatch'),
    ('bookkeeping', 'Execution bookkeeping drift'),
])
def test_real_certificate_integrity_fault_is_not_execution_refusal(v4r, monkeypatch,
                                                                     kind, expected):
    flight = _flight()
    from certified_flight import certification as C
    env = core(False)['env']
    cert = core(False)['certifier']
    real_pool = cert.pool

    def pool_then_corrupt(preference):
        # Nominal execution retains exact certificate replay checks. With a
        # hidden-truth plant, the post-selection endpoint may legitimately differ.
        if kind in ('endpoint', 'reward'):
            truth = env.truth
            env.truth = None
            real_commit = cert.commit

            def nominal_commit(pool, action):
                try:
                    return real_commit(pool, action)
                finally:
                    env.truth = truth

            monkeypatch.setattr(cert, 'commit', nominal_commit)
        pool = real_pool(preference)
        assert pool['mask'].any(), 'the canary must first obtain a real certificate'
        if kind == 'endpoint':
            real_propagate = env.propagate

            def shifted_endpoint(*args, **kwargs):
                actual = deepcopy(real_propagate(*args, **kwargs))
                actual['x'][-1, 0] += 1.0
                return actual

            monkeypatch.setattr(env, 'propagate', shifted_endpoint)
        elif kind == 'reward':
            real_reward = env.m.reward

            def changed_reward(*args, **kwargs):
                value = dict(real_reward(*args, **kwargs))
                value['reward'] += .125
                return value

            monkeypatch.setattr(env.m, 'reward', changed_reward)
        else:
            real_capture = C.capture_state

            def drifting_bookkeeping(candidate):
                state = real_capture(candidate)
                if candidate is not env:
                    state['decision_index'] += 1
                return state

            monkeypatch.setattr(C, 'capture_state', drifting_bookkeeping)
        return pool

    monkeypatch.setattr(cert, 'pool', pool_then_corrupt)
    with pytest.raises(CertificateIntegrityError, match=expected):
        flight.step(F.encode(2, 0, True))
    assert flight.G is None and not flight.done
    assert flight._evidence_exception['type'] == 'CertificateIntegrityError'


@pytest.mark.parametrize('error,reason', [
    (DomainExit('Mach outside table'), 'OUT_OF_DOMAIN:DomainExit'),
    (OracleRequired('CERTIFICATE_EXECUTION_AUDIT_REJECTED', {}, 'post', {}),
     'EXECUTION_REFUSED:CERTIFICATE_EXECUTION_AUDIT_REJECTED'),
    (CertificationRefusal('REALTIME_CERTIFICATION_DEADLINE_EXCEEDED'),
     'EXECUTION_REFUSED:REALTIME_CERTIFICATION_DEADLINE_EXCEEDED'),
])
def test_explicit_scientific_refusals_keep_failure_semantics(v4r, monkeypatch,
                                                               error, reason):
    flight = _flight()
    cert = core(False)['certifier']
    if isinstance(error, DomainExit):
        monkeypatch.setattr(cert, 'pool', lambda preference: (_ for _ in ()).throw(error))
    else:
        n = core(False)['env'].n_actions
        monkeypatch.setattr(cert, 'pool', lambda preference: dict(mask=np.array([True]+[False]*(n-1))))
        monkeypatch.setattr(cert, 'commit', lambda pool, action: (_ for _ in ()).throw(error))
    flight.step(F.encode(2, 0, True))
    assert flight.done and flight.failed and flight.G == -4.0
    assert flight.reason == reason


def test_exhausted_certificate_pool_remains_scientific_refusal(v4r, monkeypatch):
    flight = _flight()
    cert = core(False)['certifier']
    n = core(False)['env'].n_actions
    monkeypatch.setattr(cert, 'pool', lambda preference: dict(mask=np.zeros(n, bool)))
    flight.step(F.encode(2, 0, True))
    assert flight.done and flight.failed and flight.G == -4.0
    assert flight.reason == 'NOT_CERTIFIED'


def test_actual_executed_negative_margin_remains_physical_failure(v4r, monkeypatch):
    from target_rl.plan_evidence import flight_result

    flight = _flight()
    cert = core(False)['certifier']
    env = core(False)['env']
    n = env.n_actions
    monkeypatch.setattr(cert, 'pool', lambda preference: dict(mask=np.array([True]+[False]*(n-1))))

    def violated_commit(pool, action):
        env.t += 3.0
        return -4.0, True, dict(channel='FAST_APPROXIMATE', transition_started=False,
                                plant=dict(min_normalized_margin=-.01))

    monkeypatch.setattr(cert, 'commit', violated_commit)
    flight.step(F.encode(2, 0, True))
    assert flight.done and flight.failed and flight.G == -4.0
    assert flight.reason == 'TRUTH_VIOLATION'
    assert flight_result(flight, 0.0)['physical_violation']


@pytest.mark.parametrize('fault', [RuntimeError('surrogate program fault'),
                                    FloatingPointError('surrogate arithmetic fault')])
def test_real_chain_surrogate_program_fault_does_not_trigger_oracle(v4r, monkeypatch, fault):
    flight = _flight()
    env = core(False)['env']
    monkeypatch.setattr(env.controller, 'predict',
                        lambda *args: (_ for _ in ()).throw(fault))
    with pytest.raises(type(fault), match=str(fault)):
        flight.step(F.encode(2, 0, True))
    assert flight.G is None and not flight.done
    assert flight._evidence_exception['type'] == type(fault).__name__


@pytest.mark.parametrize('value,error', [([1.0, 2.0], SurrogateIntegrityError),
                                                 ([float('nan')], SurrogateNumericalError)])
def test_real_chain_invalid_surrogate_output_is_engineering_fault(v4r, monkeypatch,
                                                                    value, error):
    flight = _flight()
    env = core(False)['env']
    monkeypatch.setattr(env.controller, 'predict',
                        lambda *args: (value, {'supported': True}))
    with pytest.raises(error):
        flight.step(F.encode(2, 0, True))
    assert flight.G is None and not flight.done


def test_explicit_surrogate_support_refusal_still_requests_fallback():
    def refuse(context, head):
        raise OracleRequired('OUT_OF_DISTRIBUTION', context, head, {'supported': False})

    checked = CheckedSurrogate(SimpleNamespace(predict=refuse))
    with pytest.raises(SurrogateUnavailable) as captured:
        checked.predict({}, 'pre')
    assert captured.value.reason == 'OUT_OF_DISTRIBUTION'


@pytest.mark.parametrize('reason', ['NONFINITE_CONTROLLER_OUTPUT', 'NONFINITE_BASELINE_OUTPUT'])
def test_explicit_nonfinite_controller_refusal_is_a_numerical_fault(reason):
    def refuse(context, head):
        raise OracleRequired(reason, context, head)

    checked = CheckedSurrogate(SimpleNamespace(predict=refuse))
    with pytest.raises(SurrogateNumericalError, match=reason):
        checked.predict({}, 'pre')


def test_real_chain_true_ocp_program_fault_does_not_become_refusal(v4r, monkeypatch):
    from certified_flight.ocp import OracleController

    flight = _flight()
    env = core(False)['env']
    monkeypatch.setattr(env, 'ood_physics_fallback', False)

    def refuse(context, head):
        raise OracleRequired('OUT_OF_DISTRIBUTION', context, head)

    monkeypatch.setattr(env.controller, 'predict', refuse)
    monkeypatch.setattr(OracleController, 'predict',
                        lambda *args: (_ for _ in ()).throw(ValueError('true OCP program fault')))
    with pytest.raises(ValueError, match='true OCP program fault'):
        flight.step(F.encode(2, 0, True))
    assert flight.G is None and not flight.done
    assert flight._evidence_exception['type'] == 'ValueError'


def test_real_chain_physics_fallback_program_fault_does_not_become_refusal(v4r, monkeypatch):
    flight = _flight()
    env = core(False)['env']

    def refuse(context, head):
        raise OracleRequired('OUT_OF_DISTRIBUTION', context, head)

    monkeypatch.setattr(env.controller, 'predict', refuse)
    monkeypatch.setattr(PhysicalBaseline, 'predict',
                        lambda *args: (_ for _ in ()).throw(RuntimeError('physics fallback fault')))
    with pytest.raises(RuntimeError, match='physics fallback fault'):
        flight.step(F.encode(2, 0, True))
    assert flight.G is None and not flight.done
    assert flight._evidence_exception['type'] == 'RuntimeError'


def test_real_chain_post_corrector_program_fault_does_not_become_no_witness(v4r, monkeypatch):
    from certified_flight import corrector

    flight = _flight()
    monkeypatch.setattr(corrector, 'audit_controls',
                        lambda *args: (_ for _ in ()).throw(ValueError('post audit program fault')))
    with pytest.raises(ValueError, match='post audit program fault'):
        flight.step(F.encode(2, 0, True))
    assert flight.G is None and not flight.done


def test_post_corrector_optimizer_program_fault_is_not_a_failed_search(v4r, monkeypatch):
    from certified_flight import corrector

    _flight()
    env = core(False)['env']
    cert = core(False)['certifier']
    pool = cert.pool(np.zeros(env.n_actions))
    assert pool['mask'].any()
    info = pool['certificates'][int(np.flatnonzero(pool['mask'])[0])].info
    audit = corrector.audit_controls

    def force_search(*args):
        result = audit(*args)
        return dict(result, valid=False)

    monkeypatch.setattr(corrector, 'audit_controls', force_search)
    monkeypatch.setattr(env.post_corrector, '_function',
                        lambda *args: (_ for _ in ()).throw(RuntimeError('optimizer program fault')))
    with pytest.raises(RuntimeError, match='optimizer program fault'):
        env.post_corrector.correct(info['post_context'], info['plant']['alpha'])


@pytest.mark.parametrize('fault,expected', [
    (RuntimeError('future program fault'), RuntimeError),
    (DomainExit('future Mach domain'), None),
])
def test_lookahead_forecast_keeps_program_and_domain_outcomes_distinct(v4r, monkeypatch,
                                                                        fault, expected):
    from certified_flight.environment import FlightEnvironment

    _flight()
    env = core(False)['env']
    cert = core(False)['certifier']
    pool = cert.pool(np.zeros(env.n_actions))
    assert pool['mask'].any()
    info = pool['certificates'][int(np.flatnonzero(pool['mask'])[0])].info
    monkeypatch.setattr(FlightEnvironment, 'step',
                        lambda *args: (_ for _ in ()).throw(fault))
    call = lambda: env.lookahead_guard.forecast(info['post_context'], info['plant']['alpha'],
                                                 'equal_lift', time.perf_counter()+30.)
    if expected is None:
        assert call()['stop_reason'] == 'AERO_DOMAIN_EXIT'
    else:
        with pytest.raises(expected, match=str(fault)):
            call()
