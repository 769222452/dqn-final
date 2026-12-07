"""Learned-drag strong PC: fitting, identity, prediction wiring and telemetry recording."""
import copy
import dataclasses
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from target_rl import flight as F
from target_rl import joint_plan as J
from target_rl.v4r import drag_residual as D


def synthetic_flights(n=24, seed=3):
    rng = np.random.default_rng(seed)
    h_true = np.zeros(len(D.BASIS_NAMES))
    h_true[[0, 2, 5, 7]] = [.08, -.45, .12, .05]
    g_true = np.zeros(len(D.BASIS_NAMES))
    g_true[[0, 2, 7]] = [.06, -.4, .04]
    flights = []
    for i in range(n):
        k = rng.uniform(-.2, .3)
        m = np.linspace(7.8, 4., 300)
        cl = .06+.03*np.sin(np.linspace(0, 6, 300))
        w = rng.choice([0., .2, .4, .6, .8, 1.], 300)
        weff = np.clip(w+rng.normal(0, .02, 300), 0, 1)
        fast = 0.02+0.01*w
        lib = fast*np.exp(rng.normal(0, .01, 300))
        ratio_fast = np.exp(k+D.basis(m, cl, w)@h_true)*fast
        flights.append((f'ld_{1000+i//2}_{"FM"[i % 2]}',
                        np.column_stack([np.arange(300)*.5, m, cl, w, weff, ratio_fast, lib, fast,
                                         np.full(300, 1.)])))
    return flights, h_true


def test_basis_is_fixed():
    assert D.basis(6., .06, 0.).shape == (len(D.BASIS_NAMES),)
    assert np.allclose(D.basis(6., .06, 0.), 0)
    assert D.basis(np.ones(5)*6, np.ones(5)*.06, np.ones(5)).shape == (5, len(D.BASIS_NAMES))


def test_fit_recovers_shape_without_learning_flight_scale():
    flights, h_true = synthetic_flights()
    model = D.fit_model(flights)
    assert np.allclose(model['h']['beta'], h_true, atol=1e-6)
    assert model['h']['holdout_within_r2'] > .999
    assert set(model['holdout_scenarios']) <= {c.rsplit('_', 1)[0] for c, _ in flights}
    D.verify_model(model)


def test_model_identity_rejects_tampering():
    model = D.fit_model(synthetic_flights()[0])
    bad = copy.deepcopy(model)
    bad['h']['beta'][0] += 1e-9
    with pytest.raises(ValueError):
        D.verify_model(bad)
    with pytest.raises(ValueError):
        D.fit_model(synthetic_flights(n=4)[0])


def test_nominal_prediction_accepts_explicit_copy(monkeypatch):
    visited = []
    p = SimpleNamespace(failed=False, t=0., x=[40000., 2400., 0., 0.], min_margin=1, reason=None,
                        range_km=lambda: 0.)
    env = SimpleNamespace(w=dict(T=1200), t=0., cl_t=.03,
                          _nominal_copy=lambda: visited.append('nominal') or p)
    monkeypatch.setattr(J.F.TargetFlight, 'advance', lambda q, duration, command: setattr(q, 't', duration))
    J.nominal_prediction(env, np.array([.03]*4+[0.]*4), horizon=48, copy=lambda e: visited.append('learned') or p)
    assert visited == ['learned']
    J.nominal_prediction(env, np.array([.03]*4+[0.]*4), horizon=48)
    assert visited == ['learned', 'nominal']


@dataclasses.dataclass(frozen=True)
class _Scenario:
    k_lift: float = 1.
    k_drag: float = 1.


class _Env:
    def __init__(self, t):
        self.t = t
        self.sc = _Scenario(1., 1.07)

    def _nominal_copy(self):
        return SimpleNamespace(sc=self.sc, _cd=lambda mach, cl, wl: .02+.01*wl)


def test_learned_copy_changes_only_controller_drag(monkeypatch):
    model = D.fit_model(synthetic_flights()[0])
    learned = D.LearnedDrag(model)
    env = _Env(0.)
    build, k_hat = learned.nominal_copy_factory(env)
    assert k_hat == pytest.approx(math.exp(model['prior_log_scale']))
    p = build(env)
    assert p.sc.k_drag == pytest.approx(k_hat) and env.sc.k_drag == 1.07
    assert p._cd(6.5, .05, .6) == pytest.approx((.02+.006)*math.exp(learned.h(6.5, .05, .6)))
    monkeypatch.setattr(D.LearnedDrag, 'scale', lambda self, e: 9.)
    _, k_hat = learned.nominal_copy_factory(_Env(48.))
    assert k_hat == D.SCALE_BOUNDS[1]
    assert abs(learned.h(20., 1., 5.)) <= D.LOG_CLIP


def test_q_ratio_cap_limits_only_r_and_only_when_enabled():
    u = np.array([.94, .7, .9, .3, .5, 1.])
    assert np.array_equal(D.cap_q_ratio(u, 3, .8, None), u)
    capped = D.cap_q_ratio(u, 3, .8, .05)
    assert np.allclose(capped, [.76, .7, .76, .3, .5, 1.])
    assert np.array_equal(u, [.94, .7, .9, .3, .5, 1.])
    assert np.array_equal(D.cap_q_ratio(u, 3, 1.2, .05), u)


def test_capped_plan_is_both_predicted_and_executed(monkeypatch):
    model = D.fit_model(synthetic_flights()[0])
    seen = []

    def fake_prediction(env, u, phases, kind, w0, horizon, copy=None):
        seen.append(np.asarray(u).copy())
        return dict(endpoint=[2000., 1100.], t_end=1200., complete=True, feasible=True, min_margin=.1,
                    reason='END', error=None, wall_s=0., w0=False, horizon=1200.)
    monkeypatch.setattr(D, 'nominal_prediction', fake_prediction)
    monkeypatch.setattr(D.LearnedDrag, 'scale', lambda self, e: 1.)
    executed = []
    monkeypatch.setattr(D, 'planned_target', lambda env, u, phases, kind: executed.append(np.asarray(u).copy())
                        or (.03, 0.))
    monkeypatch.setattr(D, 'action_to_target', lambda env, cl, wl: 7)
    env = _Env(48.)
    env.k_rho = lambda: .8
    ctl = SimpleNamespace(spec=dict(D.SPEC), phases=(400., 800.), learned=D.LearnedDrag(model), n_predictions=0,
                          prediction_wall_s=0., emit=lambda r: None, q_margin=.05, n_r=3,
                          u=np.array([.9, .9, .9, 0., 0., 0.]), prepare=lambda e: None)
    ctl._capped = lambda e, u: D.LearnedDragController._capped(ctl, e, u)
    D.LearnedDragController._predict(ctl, env, ctl.u)
    assert D.LearnedDragController.action(ctl, env) == 7
    assert np.allclose(seen[0][:3], .76) and np.allclose(executed[0][:3], .76)
    assert np.allclose(ctl.u[:3], .9)


def test_recording_estimator_is_numerically_identical_and_ignores_copies():
    w = F.world(True)
    env = SimpleNamespace(t=3., w_cur=.4, est=F.LoadEstimator())
    rows = D.attach_recorder(env)
    ref = F.LoadEstimator()
    x0, x1 = [35000., 2300., -.01, 1e5], [34990., 2299.5, -.0101, 1.0115e5]
    for est in (env.est, ref):
        est.add(w, x0, x1, .05, .02, 1.01, .5)
        est.decay()
    assert vars(env.est) == vars(ref) and len(rows) == 1
    clone = copy.copy(env.est)
    clone.num, clone.den = list(clone.num), list(clone.den)
    clone.add(w, x0, x1, .05, .02, 1.01, .5)
    assert len(rows) == 1
    assert rows[0][13] == .4 and len(rows[0]) == len(D.TELEMETRY_COLUMNS)
    D.detach_recorder(env)
    env.est.add(w, x0, x1, .05, .02, 1.01, .5)
    assert len(rows) == 1


def test_measurements_recover_known_drag_ratio():
    w = F.world(True)
    model = w['model']
    x0 = [35000., 2300., -.01, 1e5]
    cl, cd, kr, dt = .05, .02, 1.02, .5
    xm = x0
    _, q = model.rhs(xm, cl, cd, kr)
    drag = 1.3*q['q_dyn']*model.S*cd
    v1 = x0[1]-(drag/model.m+model.atm.gravity(x0[0])*math.sin(x0[2]))*dt
    row = [3., *x0, x0[0], v1, x0[2], x0[3], cl, cd, kr, dt, .0, 1., 1.]
    m = D.measurements([row])
    assert m.shape == (1, 9)
    assert m[0, 5]/cd == pytest.approx(1.3, rel=2e-3)
