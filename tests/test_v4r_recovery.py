"""Recovery candidates stay in the deployed box and retain failed searches."""
from types import SimpleNamespace

import numpy as np
import pytest

from target_rl.v4r import recovery as R


@pytest.fixture(autouse=True)
def fixed_parameter_bounds(monkeypatch):
    monkeypatch.setattr(R, 'bounds', lambda: (np.array([.3]*3+[0.]*3),
                                               np.array([.95]*3+[1.]*3)))


def test_proposals_respect_elapsed_phases_and_deployed_delta():
    base = np.array([.8, .75, .7, .55, .6, .65])
    early = R.executable_proposals(base, 48., (400., 800.))
    late = R.executable_proposals(base, 450., (400., 800.))
    assert early and late
    assert len(early) == len({tuple(u) for _, u in early})
    for _, plan in early + late:
        assert np.all(np.abs(plan-base) <= R.DELTA+1e-12)
        assert np.all(plan[:3] >= .3) and np.all(plan[:3] <= .95)
        assert np.all(plan[3:] >= 0.) and np.all(plan[3:] <= 1.)
    assert all(u[0] == base[0] and u[3] == base[3] for _, u in late)


def test_incomplete_endpoints_do_not_enter_terminal_scoring():
    env = SimpleNamespace(t=48., target=SimpleNamespace(range_km=2000., speed_mps=1100.))
    base = np.array([.8, .75, .7, .55, .6, .65])
    seen = []
    def predict(_env, plan, *, tag):
        seen.append(tag)
        if tag.endswith('current_w_down'):
            return dict(endpoint=[2000., 1100.], complete=False, feasible=False,
                        t_end=900., reason='VIOLATION:mach_lo', min_margin=-.01)
        if tag.endswith('future_w_down'):
            return dict(endpoint=[2001., 1102.], complete=True, feasible=True,
                        t_end=1200., reason=None, min_margin=.1)
        return dict(endpoint=[2000., 1100.], complete=True, feasible=False,
                    t_end=1200., reason=None, min_margin=-.01)
    result = R.nominal_recovery_search(predict, env, base)
    assert result['status'] == 'NOMINAL_CANDIDATE_ONLY'
    assert result['selected']['name'] == 'future_w_down'
    assert result['selected']['terminal_score'] == pytest.approx((1./5.)**2+(2./25.)**2)
    assert result['complete_feasible_count'] == 1
    assert len(seen) == len(result['tested'])


def test_failed_recovery_remains_a_failed_hold(monkeypatch):
    base = np.array([.8, .75, .7, .55, .6, .65])
    def fake_prepare(self, env, label_diagnostics=False):
        assert label_diagnostics
        self.next_cycle = env.t+48.
        self.last_label_diagnostic = dict(status='FAILED_HOLD', base_complete=False,
                                          initial_plan=base.tolist(), final_plan=base.tolist(),
                                          stop_reason='base_incomplete')
    monkeypatch.setattr(R.LearnedDragController, 'prepare', fake_prepare)
    controller = R.RecoveryLearnedDragController.__new__(R.RecoveryLearnedDragController)
    controller.next_cycle = 0.
    controller.u = base.copy()
    controller.legacy = SimpleNamespace(u=base.copy(), last_correction={})
    controller.phases = (400., 800.)
    controller.spec = {'id': 'test'}
    controller.emit = lambda _: None
    controller._predict = lambda env, plan, tag: dict(endpoint=[0., 0.], complete=False,
        feasible=False, t_end=900., reason='VIOLATION:mach_lo', min_margin=-.01)
    env = SimpleNamespace(t=48., target=SimpleNamespace(range_km=2000., speed_mps=1100.))
    controller.prepare(env)
    assert controller.last_label_diagnostic['status'] == 'FAILED_HOLD'
    assert controller.last_label_diagnostic['recovery']['status'] == 'NOT_FOUND'
    assert np.array_equal(controller.u, base)


def test_found_recovery_is_recorded_only_as_nominal_candidate(monkeypatch):
    base = np.array([.8, .75, .7, .55, .6, .65])
    def fake_prepare(self, env, label_diagnostics=False):
        self.next_cycle = env.t+48.
        self.last_label_diagnostic = dict(status='FAILED_HOLD', base_complete=False,
                                          initial_plan=base.tolist(), final_plan=base.tolist(),
                                          stop_reason='base_incomplete')
    monkeypatch.setattr(R.LearnedDragController, 'prepare', fake_prepare)
    controller = R.RecoveryLearnedDragController.__new__(R.RecoveryLearnedDragController)
    controller.next_cycle = 0.
    controller.u = base.copy()
    controller.legacy = SimpleNamespace(u=base.copy(), last_correction={})
    controller.phases = (400., 800.)
    controller.spec = {'id': 'test'}
    controller.emit = lambda _: None
    def predict(env, plan, tag):
        feasible = tag.endswith('future_w_down')
        return dict(endpoint=[2000., 1100.], complete=feasible, feasible=feasible,
                    t_end=1200. if feasible else 900., reason=None if feasible else 'VIOLATION:mach_lo',
                    min_margin=.2 if feasible else -.01)
    controller._predict = predict
    env = SimpleNamespace(t=48., target=SimpleNamespace(range_km=2000., speed_mps=1100.))
    controller.prepare(env)
    assert controller.last_label_diagnostic['status'] == 'NOMINAL_CANDIDATE_ONLY'
    assert controller.last_label_diagnostic['base_diagnostic']['status'] == 'FAILED_HOLD'
    assert np.all(np.abs(controller.u-base) <= R.DELTA+1e-12)
    assert np.array_equal(controller.u, controller.legacy.u)
