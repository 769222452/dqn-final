"""Scientific interface, fair-case selection, search, and cache regression tests."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from target_rl import joint_plan as J
from target_rl.joint_experiment import select_cases


def test_twelve_methods_and_paired_interventions():
    ms = J.methods()
    assert len(ms) == len({r['id'] for r in ms}) == 12
    assert [r['i_w_brake'] for r in ms[:4]] == [1, 2, 3, 4]
    for a, b in [(4, 1), (5, 3)]:
        aa, bb = dict(ms[a]), dict(ms[b])
        for d in (aa, bb):
            d.pop('id'); d.pop('t_brake')
        assert aa == bb
    aa, bb = dict(ms[9]), dict(ms[10])
    for d in (aa, bb):
        d.pop('id'); d.pop('predict_w0')
    assert aa == bb


def test_case_selection_does_not_use_results_or_future_disturbance():
    rows = [dict(scenario=dict(seed=1100+i), target=dict(range_km=2000+i*7, speed_mps=1100+i*3)) for i in range(32)]
    a = [r['case'] for r in select_cases(rows)]
    assert len(a) == 20 and set(range(1, 32, 2)).issubset(a)
    for row in rows:
        row.update(hit=True, G=9)
        row['scenario'].update(k_lift=9., k_drag=8.)
    assert [r['case'] for r in select_cases(rows)] == a


@pytest.mark.parametrize('time,expected', [(0, 0), (299.9, 0), (300, 1), (600, 2), (900, 3)])
def test_phase_boundaries(time, expected):
    assert J.phase(time) == expected


def test_action_projection_preserves_increment_and_discrete_morph(monkeypatch):
    monkeypatch.setattr(J.F, 'encode', lambda i, j, m: 6*i+j)
    env = SimpleNamespace(w=dict(cl_levels=[-.005, -.0025, 0, .0025, .005],
                                w_levels=[0, .2, .4, .6, .8, 1]), cl_t=.03)
    assert J.action_to_target(env, .12, .51) == 4*6+3
    assert J.action_to_target(env, -.01, .3) == 1
    assert J.action_to_target(env, .03, 0) == 12


def test_nominal_failure_is_not_a_feasible_endpoint(monkeypatch):
    p = SimpleNamespace(w=dict(T=1200), failed=False, t=0., x=[40000., 2400., 0., 0.],
                        min_margin=1, reason=None, range_km=lambda: 0.)
    env = SimpleNamespace(w=dict(T=1200), t=0., cl_t=.03, _nominal_copy=lambda: p)
    def fail(*a):
        raise FloatingPointError('diagnostic example')
    monkeypatch.setattr(J.F.TargetFlight, 'advance', fail)
    r = J.nominal_prediction(env, np.array([.03]*4+[0.]*4))
    assert not r['complete'] and not r['feasible']
    assert r['error']['type'] == 'FloatingPointError'


def test_joint_corrector_cannot_accept_an_incomplete_low_error(monkeypatch):
    env = SimpleNamespace(cl_t=.03, t=0., target=SimpleNamespace(range_km=2100., speed_mps=1100.),
                          w=dict(cl_clip=[-.01, .12]))
    controller = J.JointController(J.methods()[10], env)
    before = controller.u.copy()
    controller._predict = lambda *a, **kw: dict(endpoint=[2100., 1100.], complete=False, feasible=False)
    controller.prepare(env)
    assert np.array_equal(controller.u, before)
    assert controller.optimization_stop == 'incomplete_base_prediction_retained'


def test_nominal_search_budget_is_explicit():
    assert J.methods()[8]['maxfev'] == 150
    assert J.CYCLE == 48 and J.PHASES == (300., 600., 900.)


def test_r_law_does_not_subtract_gamma_twice(monkeypatch):
    env = SimpleNamespace(t=0., x=[1, 2, .01, 0], kg=1.,
                          w=dict(prot=dict(kp=2., kg=1.), model=None, qmax=80000.), q=lambda: 50000.)
    monkeypatch.setattr(J.F, 'law_cl', lambda *args: .02)
    cl, wl = J.planned_target(env, [.8]*3+[.2]*3, (400., 800.), 'r')
    assert cl == pytest.approx(.03) and wl == .2


def test_search_updates_only_current_and_future_phases():
    env = SimpleNamespace(cl_t=.03, t=600., target=SimpleNamespace(range_km=2100., speed_mps=1100.),
                          w=dict(cl_clip=[-.01, .12]))
    controller = J.JointController(J.methods()[10], env)
    start = controller.u.copy()
    def fake(_, u, **kwargs):
        return dict(endpoint=[2100.+100*u[2], 1100.+100*u[6]], complete=True, feasible=True)
    controller._predict = fake
    controller.prepare(env)
    assert np.array_equal(controller.u[[0, 1, 4, 5]], start[[0, 1, 4, 5]])


def test_predictor_uses_only_existing_nominal_copy(monkeypatch):
    visited = []
    p = SimpleNamespace(failed=False, t=0., x=[40000., 2400., 0., 0.],
                        min_margin=1, reason=None, range_km=lambda: 0.)
    env = SimpleNamespace(w=dict(T=1200), t=0., cl_t=.03,
                          _nominal_copy=lambda: visited.append('nominal') or p)
    def advance(q, duration, command):
        q.t = duration
    monkeypatch.setattr(J.F.TargetFlight, 'advance', advance)
    row = J.nominal_prediction(env, np.array([.03]*4+[0.]*4), horizon=48)
    assert visited == ['nominal'] and row['t_end'] == 48 and row['complete']
