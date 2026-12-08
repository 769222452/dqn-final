"""MBRL policy control: network gradients, squashing, distillation fit, identity and flight wiring."""
import copy
import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
os.environ.setdefault('TARGET_RL_CONFIG', 'configs/v4r_decision_restart_s23.yaml')
from target_rl.plan_identity import content_hash
from target_rl.v4r import drag_residual as D
from target_rl.v4r import policy_control as P

FAST_CFG = dict(steps=3000, lr=3e-3, batch=128, eval_every=100, patience=8, l2=1e-6)


@pytest.fixture(scope='module')
def drag_model():
    from test_v4r_learned_drag import synthetic_flights
    flights, _ = synthetic_flights()
    return D.fit_model(flights)


def synthetic_samples(n=24, seed=11):
    """First-cycle plans and later small corrections from fixed smooth maps."""
    rng = np.random.default_rng(seed)
    lo, hi = P.bounds()
    samples = []
    for i in range(n):
        obs = rng.normal(0., 1., (25, P.OBS_DIM))
        obs[:, -6:] = lo+(hi-lo)*rng.uniform(.1, .9, (25, 6))
        z = np.stack([.8*obs[:, 0], -.6*obs[:, 1], .4*obs[:, 2]*obs[:, 3], obs[:, 4],
                      -.5*obs[:, 5], .3*obs[:, 6]], axis=1)
        plans = lo+(hi-lo)/(1.+np.exp(-z))
        delta = .8*P.DELTA*np.tanh(np.stack([obs[:, 7], -obs[:, 8], obs[:, 9], obs[:, 10],
                                             -obs[:, 11], obs[:, 12]], axis=1))
        plans[1:] = obs[1:, -6:]+delta[1:]
        samples.append((f'ld_{5000+i//2}_{"FM"[i % 2]}', obs, plans))
    return samples


@pytest.fixture(scope='module')
def policy(drag_model):
    return P.fit_policy(synthetic_samples(), drag_model, certifier_q_margin=.05, hidden=24,
                        cfg=FAST_CFG)


def test_backward_matches_finite_differences():
    rng = np.random.default_rng(0)
    params = P.init(rng, (4, 5, 6))
    X = rng.normal(0., 1., (17, 4))
    dout = rng.normal(0., 1., (17, 6))
    _, acts = P.forward(params, X)
    grads = P.backward(params, acts, dout)
    eps = 1e-6
    for p, g in zip(params, grads):
        assert g.shape == p.shape
        it = np.ndindex(*p.shape)
        for idx in [next(it) for _ in range(min(4, p.size))]:
            orig = p[idx]
            p[idx] = orig+eps
            up = (P.forward(params, X)[0]*dout).sum()
            p[idx] = orig-eps
            dn = (P.forward(params, X)[0]*dout).sum()
            p[idx] = orig
            assert g[idx] == pytest.approx((up-dn)/(2*eps), rel=1e-4, abs=1e-6)


def test_squash_stays_inside_the_box():
    lo, hi = P.bounds()
    assert np.all(P.squash(np.full(6, 50.), lo, hi) <= hi+1e-12)
    assert np.all(P.squash(np.full(6, -50.), lo, hi) >= lo-1e-12)
    assert P.squash(np.zeros(6), lo, hi) == pytest.approx((lo+hi)/2)


def test_fit_policy_distills_the_map(policy):
    assert policy['schema'] == P.SCHEMA
    assert max(policy['correction_diagnostics']['holdout_rmse']) < .12
    assert policy['n_flights'] == 24 and policy['n_plans'] == 600
    assert policy['sha256'] == content_hash({k: v for k, v in policy.items() if k != 'sha256'})
    assert policy['certifier_q_margin'] == .05
    assert len(policy['holdout_scenarios']) == 3


def test_verify_policy_rejects_tampering(policy):
    assert D.verify_model(copy.deepcopy(policy))['schema'] == P.SCHEMA
    bad = copy.deepcopy(policy)
    bad['plan_head'][0][0][0] += 1e-6
    with pytest.raises(ValueError):
        P.verify_policy(bad)
    bad = copy.deepcopy(policy)
    bad['drag_model']['h']['beta'][0] += 1e-6
    bad['sha256'] = content_hash({k: v for k, v in bad.items() if k != 'sha256'})
    with pytest.raises(ValueError):
        P.verify_policy(bad)


def test_controller_replans_once_per_cycle_and_respects_the_box(policy, monkeypatch):
    controller = P.PolicyController.__new__(P.PolicyController)
    controller.policy = copy.deepcopy(policy)
    controller.heads = [[np.asarray(p, float) for p in policy[h]]
                        for h in ('plan_head', 'correction_head')]
    controller.mean = np.asarray(policy['obs_mean'], float)
    controller.std = np.asarray(policy['obs_std'], float)
    controller.lo, controller.hi = (np.asarray(b, float) for b in policy['bounds'])
    controller.delta = np.asarray(policy['delta'], float)
    controller.phases = [float(p) for p in policy['phases']]
    controller.q_margin = policy['certifier_q_margin']
    controller.next_cycle = 0.
    controller.cycles = 0
    controller.inference_wall_s = 0.
    controller.u = None
    calls = dict(observe=0, flown=[])
    monkeypatch.setattr(P, 'observe', lambda env, learned, prev: np.zeros(P.OBS_DIM))
    controller.learned = None

    def fake_planned(env, u, phases, kind):
        calls['flown'].append(np.asarray(u, float).copy())
        return .05, u[3]
    monkeypatch.setattr(P, 'planned_target', fake_planned)
    monkeypatch.setattr(P, 'action_to_target', lambda env, cl, wl: 0)

    class Env:
        t, _k = 0., .8
        def k_rho(self):
            return self._k
    env = Env()
    controller.action(env)
    env.t = 3.
    controller.action(env)
    assert controller.cycles == 1
    first = controller.u.copy()
    env.t = P.CYCLE
    controller.action(env)
    assert controller.cycles == 2
    assert np.all(np.abs(controller.u-first) <= controller.delta+1e-12)
    for flown in calls['flown']:
        assert np.all(flown[:3] <= min(controller.hi[0], .95*env._k)+1e-12)
        assert np.all(flown >= controller.lo-1e-12)
        assert np.all(flown[3:] <= 1.+1e-12)


def test_fit_seeds_include_the_embedded_drag_model(policy):
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('v4r_learned_drag', root/'scripts'/'v4r_learned_drag.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    seeds = driver._fit_seeds(policy)
    assert 5000 in seeds and 5011 in seeds
    assert 1000 in seeds  # from the embedded drag model fit on ld_1000..
