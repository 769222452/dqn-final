"""Regressions for causal certificates, online density and plan relabeling."""
from types import SimpleNamespace

import numpy as np
import pytest

from target_rl import baselines as B, config, flight as F
from target_rl.chain import ChainFlight, core, _CORE
from target_rl.scenario import Target, scenario
from target_rl.v4r import policy_control as P


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv('TARGET_RL_CONFIG', 'configs/v4r_full.yaml')
    config.load.cache_clear()
    # Other profile tests may have populated this process-wide certified chain.
    _CORE.clear()
    yield
    _CORE.clear()
    config.load.cache_clear()


def test_hidden_truth_is_used_only_after_certificate_selection(configured, monkeypatch):
    flight = ChainFlight(scenario('L2', 21000), Target('p0_canary', 2100., 1400.), True)
    env, cert = core(False)['env'], core(False)['certifier']
    original_integrate = env.truth.integrate
    original_pool = cert.pool
    original_commit = cert.commit
    probing = False
    truth_calls = 0
    density_rows = []
    committed = []
    original_add = flight.est.add

    def guarded_integrate(*args, **kwargs):
        nonlocal truth_calls
        assert not probing, 'hidden truth was used to choose a certificate'
        truth_calls += 1
        return original_integrate(*args, **kwargs)

    def guarded_pool(preference):
        nonlocal probing
        probing = True
        try:
            return original_pool(preference)
        finally:
            probing = False

    def record_density(*args):
        density_rows.append((args[1], args[2], args[5]))
        return original_add(*args)

    def record_commit(pool, action):
        result = original_commit(pool, action)
        proof = pool['certificates'][action]
        committed.append((proof.info['plant']['x'][-1], result[2]['plant']['x'][-1]))
        return result

    monkeypatch.setattr(env.truth, 'integrate', guarded_integrate)
    monkeypatch.setattr(cert, 'pool', guarded_pool)
    monkeypatch.setattr(cert, 'commit', record_commit)
    monkeypatch.setattr(flight.est, 'add', record_density)
    flight.step(F.encode(2, 0, True))
    assert flight.steps > 0 and truth_calls == flight.steps
    assert any(not np.array_equal(nominal, actual) for nominal, actual in committed)
    assert len(density_rows) == 6*flight.steps
    for x0, x1, k in density_rows:
        assert k == pytest.approx(flight.field(.5*(x0[3]+x1[3])), abs=1e-14)
    assert density_rows[0][2] != density_rows[-1][2]


def test_pc_does_not_differentiate_an_invalid_prediction(configured):
    pc = B.PredictorCorrector('pc_strong')
    initial = pc.u.copy()
    calls = 0

    def prediction(env, u):
        nonlocal calls
        calls += 1
        return np.array([2100., 1400.]), calls != 2, calls != 2

    pc._predict = prediction
    env = SimpleNamespace(t=0., target=SimpleNamespace(range_km=2100., speed_mps=1400.))
    pc.correct(env, 2)
    assert calls == 2
    np.testing.assert_array_equal(pc.u, initial)


def test_pc_marks_an_early_terminal_prediction_incomplete(configured):
    class EarlyPrediction:
        t = 600.
        failed = False
        min_margin = 1.
        x = [0., 1400.]

        def advance(self, duration, command):
            pass

        def range_km(self):
            return 2100.

    env = SimpleNamespace(fork=EarlyPrediction, field=None, sc=None, morph=True,
                          w={'T': 1200.}, t=0.)
    endpoint, feasible, complete = B.predict(env, np.ones(6), [400., 800.],
                                              {'predict_dt_s': 4., 'margin': 0.},
                                              oracle=True, return_complete=True)
    np.testing.assert_array_equal(endpoint, [2100., 1400.])
    assert not feasible and not complete


def test_student_relabeling_warm_starts_from_student_plan(configured, monkeypatch):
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

        def prepare(self, env):
            self.u = self.legacy.u.copy()+1.
            self.legacy.u = self.u.copy()
            self.next_cycle = env.t+P.CYCLE

    class Student:
        def __init__(self, env, policy):
            self.u = None

        def plan(self, env):
            return np.full(6, 5. if self.u is None else 6.)

        def action(self, env):
            self.u = self.plan(env)
            return 0

    monkeypatch.setattr(flights, 'new_flight', lambda *args: Env())
    monkeypatch.setattr(plan_evidence, 'flight_result', lambda *args: {})
    monkeypatch.setattr(plan_evidence, 'close_evidence', lambda *args: None)
    monkeypatch.setattr(P, 'LearnedDragController', Teacher)
    monkeypatch.setattr(P, 'PolicyController', Student)
    monkeypatch.setattr(P, 'observe', lambda env, learned, prev: np.r_[np.zeros(P.OBS_DIM-6), prev])
    rows = P.collect_flight({'case_id': 'p0'}, {}, {}, policy={})
    np.testing.assert_array_equal(rows['obs'][1, -6:], np.full(6, 5.))
    np.testing.assert_array_equal(rows['plans'][1], np.full(6, 6.))
