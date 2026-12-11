"""Exact-state branch semantics for the new recovery experiment."""
from copy import deepcopy

import numpy as np
import pytest

from target_rl.v4r import recovery_branch as B


class FakeFlight:
    def __init__(self, t=48., distance=0.):
        self.t = t
        self.distance = distance
        self.done = False
        self.phys = False
        self.morph = True
        self.w_cur = 0.
        self.reason = None

    def step(self, action):
        self.distance += action/100.
        self.t += 12.
        if self.t >= 1200.:
            self.done = True
            self.reason = 'END'


class FakeController:
    def __init__(self, env, policy):
        self.policy = policy
        self.u = None
        self.next_cycle = 0.
        self.cycles = 0

    def plan(self, env):
        old = np.asarray(self.u if self.u is not None else [.5]*6)
        return np.clip(old+.02+env.distance/100000., 0., 1.)

    def action(self, env):
        if self.u is None or env.t >= self.next_cycle-1e-9:
            self.u = self.plan(env)
            self.next_cycle = env.t+B.CYCLE
            self.cycles += 1
        return round(float(self.u[0])*100)


@pytest.fixture
def stubbed_chain(monkeypatch):
    monkeypatch.setattr(B.config, 'load', lambda: {'mission': {'duration_s': 1200}})
    monkeypatch.setattr(B, 'verify_policy', lambda policy: policy)
    monkeypatch.setattr(B, 'PolicyController', FakeController)
    monkeypatch.setattr(B, 'snapshot_flight', lambda env, include_evidence=False:
                        {'attributes': {'t': env.t, 'done': env.done}, 'distance': env.distance,
                         'hidden_plant_state': 'same-realization'})
    monkeypatch.setattr(B, 'restore_flight', lambda s, *args, **kwargs:
                        FakeFlight(s['attributes']['t'], s['distance']))
    monkeypatch.setattr(B, 'flight_result', lambda env, wall_s=None:
                        {'G': env.distance/100., 'hit': env.distance > 40.,
                         't_end': env.t, 'range_km': env.distance, 'V_end': 1100.,
                         'reason': env.reason, 'failure_category': 'COMPLETED_HIT',
                         'n_switches': 0})
    monkeypatch.setattr(B, 'validate_outcome', lambda *args, **kwargs: None)
    monkeypatch.setattr(B, 'close_evidence', lambda env: None)
    return {'sha256': 'frozen-v12', 'bounds': [[0.]*6,[1.]*6],
            'delta': [.08]*6, 'phases': [400., 800.]}


def test_one_cycle_override_then_closed_loop_continuation(stubbed_chain):
    policy = stubbed_chain
    env = FakeFlight()
    controller = FakeController(env, policy)
    controller.u = np.array([.5]*6)
    controller.next_cycle = 48.
    controller.cycles = 1
    state = B.capture_branch(env, controller, 'separate-study')
    baseline = B.run_suffix(state, policy, 'separate-study')
    candidate = np.array([.56]*6)
    paired = B.paired_suffix(state, policy, 'separate-study', candidate, baseline=baseline)
    assert paired['snapshot_hash'] == state['snapshot_hash']
    assert paired['advantage'] > 0
    assert baseline['plans'][0]['source'] == 'frozen_parent'
    assert paired['trial']['plans'][0]['source'] == 'candidate_once'
    assert paired['trial']['plans'][1]['source'] == 'frozen_parent'
    assert paired['trial']['plans'][1]['parameters'] != baseline['plans'][1]['parameters']
    assert paired['trial']['decisions'][0]['low_action'] != baseline['decisions'][0]['low_action']
    assert all(row['low_action'] == baseline['decisions'][i]['low_action']
               for i, row in enumerate(B.run_suffix(state, policy, 'separate-study')['decisions']))


def test_same_first_plan_has_identical_scientific_result(stubbed_chain):
    policy = stubbed_chain
    env = FakeFlight()
    controller = FakeController(env, policy)
    controller.u = np.array([.5]*6)
    controller.next_cycle = 48.
    controller.cycles = 1
    state = B.capture_branch(env, controller, 'separate-study')
    baseline = B.run_suffix(state, policy, 'separate-study')
    chosen = baseline['plans'][0]['parameters']
    paired = B.paired_suffix(state, policy, 'separate-study', chosen, baseline=baseline)
    assert paired['advantage'] == 0.
    assert paired['trial']['result']['range_km'] == baseline['result']['range_km']


def test_mismatched_identity_and_unexecutable_plan_fail_closed(stubbed_chain):
    policy = stubbed_chain
    env = FakeFlight()
    controller = FakeController(env, policy)
    controller.u = np.array([.5]*6)
    controller.next_cycle = 48.
    controller.cycles = 1
    state = B.capture_branch(env, controller, 'separate-study')
    with pytest.raises(ValueError, match='cannot be emitted'):
        B.run_suffix(state, policy, 'separate-study', candidate=[.9]*6)
    with pytest.raises(ValueError, match='experiment identity'):
        B.run_suffix(state, policy, 'wrong-study')
    changed = deepcopy(state)
    changed['flight']['hidden_plant_state'] = 'different-realization'
    with pytest.raises(ValueError, match='snapshot changed'):
        B.run_suffix(changed, policy, 'separate-study')


def test_cached_baseline_binds_controller_memory_and_experiment(stubbed_chain):
    policy = stubbed_chain
    env = FakeFlight()
    controller = FakeController(env, policy)
    controller.u = np.array([.5]*6)
    controller.next_cycle = 48.
    controller.cycles = 1
    state = B.capture_branch(env, controller, 'separate-study')
    baseline = B.run_suffix(state, policy, 'separate-study')
    changed_memory = deepcopy(state)
    changed_memory['controller']['u'] = [.52]*6
    changed_memory['id'] = B.content_hash({k: v for k, v in changed_memory.items() if k != 'id'})
    with pytest.raises(ValueError, match='different parent'):
        B.paired_suffix(changed_memory, policy, 'separate-study', [.56]*6,
                        baseline=baseline)
    changed_experiment = deepcopy(state)
    changed_experiment['experiment_id'] = 'different-study'
    changed_experiment['id'] = B.content_hash({k: v for k, v in changed_experiment.items() if k != 'id'})
    with pytest.raises(ValueError, match='different parent'):
        B.paired_suffix(changed_experiment, policy, 'different-study', [.56]*6,
                        baseline=baseline)


def test_elapsed_phase_cannot_change_in_branch(stubbed_chain):
    policy = dict(stubbed_chain, phases=[400., 800.])
    env = FakeFlight(t=432.)
    controller = FakeController(env, policy)
    controller.u = np.array([.5]*6)
    controller.next_cycle = 432.
    controller.cycles = 9
    state = B.capture_branch(env, controller, 'separate-study')
    with pytest.raises(ValueError, match='already completed'):
        B.candidate_in_deployed_box(state, policy, [.51, .5, .5, .5, .5, .5])
