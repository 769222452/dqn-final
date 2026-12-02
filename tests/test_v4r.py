"""V4R behavior contracts independent of long paid rollouts."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from target_rl import config, flight as F
from target_rl.plan_identity import content_hash
from target_rl.v4r.actions import action_manifest, execute_macro
from target_rl.v4r.contracts import (_target, actor_contract, expected_work,
                                     region, split_cases, validate)
from target_rl.v4r.learning import (choose, dataset, differential_loss_grad,
                                    fit_member, fit_stage, grouped_holdout, scores)
from target_rl.v4r.observation import NAMES_UNITS, Observation
from target_rl.v4r.rollout import legacy_parent, parent_from_manifest


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv('TARGET_RL_CONFIG', 'configs/v4r_full.yaml')
    config.load.cache_clear()
    value = config.load()
    yield value
    config.load.cache_clear()


def test_full_contract_and_distinct_action_dictionaries(cfg):
    validate(cfg)
    assert len(action_manifest(cfg, True)) == 31
    assert len(action_manifest(cfg, False)) == 6
    assert action_manifest(cfg, True)[-1].name == 'LEGACY_RULE'
    assert action_manifest(cfg, False)[-1].name == 'LEGACY_RULE'
    assert F.n_actions(True) == 30
    assert F.n_actions(False) == 5
    assert len(NAMES_UNITS) == 30
    assert expected_work(cfg)['maximum_alternative_suffixes'] == 336000


class FakeFlight:
    def __init__(self):
        self.done = False
        self.t = 0.0
        self.cl_t = 0.04
        self.w_cur = 0.0
        self.reason = None
        self.x = [40000.0, 2500.0, 0.0, 0.0]
        self.kg = 1.0
        self.morph = True
        self.w = dict(T=1200.0, decision=12.0, cl_levels=[-0.005, -0.0025, 0, 0.0025, 0.005],
                      w_levels=[0, .2, .4, .6, .8, 1], cl_clip=[-.01, .12], qmax=80000.0,
                      prot=dict(kp=2.0, kg=1.0), model=object())
        self.calls = []

    def q(self):
        return 50000.0

    def features(self, extra=True):
        return [0.0] * 40

    def step(self, action):
        self.calls.append((self.t, action))
        self.t += 12.0
        self.cl_t += self.w['cl_levels'][F.decode(action, True)[0]]
        self.w_cur = self.w['w_levels'][F.decode(action, True)[1]]
        if self.t >= 1200.0:
            self.done = True


def test_macro_clock_and_legacy_recomputes_each_original_decision(cfg, monkeypatch):
    calls = []
    monkeypatch.setattr('target_rl.v4r.actions.policy.initial_action',
                        lambda rule, features: calls.append(rule.copy()) or F.encode(2, 0, True))
    env = FakeFlight()
    execute_macro(env, action_manifest(cfg, True)[-1], cfg)
    assert len(calls) == len(env.calls) == 4
    assert env.t == 48.0
    assert all(call['morph'] for call in calls)
    with pytest.raises(ValueError, match='boundary'):
        env.t = 49.0
        execute_macro(env, action_manifest(cfg, True)[-1], cfg)


def test_differential_gradient_includes_baseline_head():
    rng = np.random.default_rng(3)
    params = [(rng.normal(size=(3, 4)) * .2, rng.normal(size=4) * .1),
              (rng.normal(size=(4, 3)) * .2, rng.normal(size=3) * .1)]
    x = rng.normal(size=(5, 3))
    a0 = np.array([0, 1, 2, 1, 0])
    target = rng.normal(size=(5, 3))
    _, grads = differential_loss_grad(params, x, target, a0, 0.001)
    eps = 1e-6
    for layer in range(len(params)):
        for which in (0, 1):
            array = params[layer][which]
            for index in np.ndindex(array.shape):
                plus = [(w.copy(), b.copy()) for w, b in params]
                minus = [(w.copy(), b.copy()) for w, b in params]
                plus[layer][which][index] += eps
                minus[layer][which][index] -= eps
                p, _ = differential_loss_grad(plus, x, target, a0, 0.001)
                m, _ = differential_loss_grad(minus, x, target, a0, 0.001)
                assert abs((p-m)/(2*eps) - grads[layer][which][index]) < 1e-7


def test_grouped_bootstrap_and_parent_tie():
    rng = np.random.default_rng(5)
    groups = np.array([str(i//2) for i in range(20)])
    train, valid = grouped_holdout(groups, 17)
    assert not set(groups[train]) & set(groups[valid])
    x = rng.normal(size=(20, 3))
    a0 = np.array([i % 3 for i in range(20)])
    a = np.zeros((20, 3))
    a[:, 1] = 0.1
    m = fit_member(x[train], a[train], a0[train], groups[train], 17,
                   hidden=(4, 4), steps=5, checkpoint_every=1)
    assert not set(m['bootstrap_groups']) & set(m['oob_groups'])
    score, mean, std = scores([m] * 5, x[valid], a0[valid])
    assert np.all(score[np.arange(len(score)), a0[valid]] == 0)
    assert np.max(std) < 1e-12
    assert np.array_equal(choose(np.zeros_like(score), a0[valid]), a0[valid])


def test_legacy_policy_cannot_load_old_action_schema(cfg):
    parent = legacy_parent(cfg, True, 'experiment-test')
    assert parent.choose(Observation((0.0,) * 30)) == 30
    assert parent_from_manifest(cfg, parent.manifest).identity == parent.identity
    altered = json.loads(json.dumps(parent.manifest))
    altered['macro']['duration_s'] = 96.0
    with pytest.raises(ValueError):
        parent_from_manifest(cfg, altered)
    assert actor_contract(cfg)['action_morph'][-1]['name'] == 'LEGACY_RULE'


def test_batched_frozen_target_sampling_matches_original(cfg):
    from target_rl.region import v2_target
    r = region(cfg)
    for seed in (21000, 22000, 24000):
        for stratum in ('F', 'M'):
            assert _target(seed, stratum, 'x', r, cfg) == v2_target(seed, stratum, 'x', 0, r, cfg)


def _flight(cfg, morph):
    from target_rl.scenario import scenario, Target
    from target_rl.plan_evidence import RecordedChainFlight
    return RecordedChainFlight(scenario('L2', 21000, cfg),
                               Target('v4r_contract_probe', 2100., 1400.), morph)


def test_all_2091_and_fixed_geometry_real_execution(cfg):
    from target_rl.chain import core
    cert = core(False)['env']
    assert cert.oracle_enabled
    assert len(cert.db.candidates) == len(set(cert.db.candidates.tolist())) == 2091
    env = _flight(cfg, False)
    execute_macro(env, action_manifest(cfg, False)[2], cfg)
    trans = env.chain_state['transition']
    assert env.t == 48.0 and env.steps == 16
    assert env.n_switches == 0
    assert trans.source == trans.target == cert.db.index['F8D_01351']


@pytest.mark.parametrize('morph', [False, True])
def test_legacy_macro_matches_original_rule_on_certified_chain(cfg, morph):
    from target_rl import policy
    from target_rl.plan_evidence import snapshot_flight
    from target_rl.plan_identity import snapshot_hash

    direct = _flight(cfg, morph)
    wrapped = _flight(cfg, morph)
    direct_actions = []
    while not direct.done and direct.t < 48.0:
        rule = dict(cfg['start_rule'], kind='pfb', morph=morph)
        action = int(policy.initial_action(rule, direct.features(extra=True)))
        direct_actions.append(action)
        direct.step(action)
    choices = []
    execute_macro(wrapped, action_manifest(cfg, morph)[-1], cfg, choices)
    assert [item['low_action'] for item in choices] == direct_actions
    assert snapshot_hash(snapshot_flight(wrapped, include_evidence=False)) == snapshot_hash(
        snapshot_flight(direct, include_evidence=False))


def test_noninitial_snapshot_preserves_controller_and_truth_state(cfg):
    from target_rl.plan_evidence import snapshot_flight, restore_flight
    from target_rl.plan_identity import snapshot_hash
    env = _flight(cfg, True)
    execute_macro(env, action_manifest(cfg, True)[-1], cfg)
    snap = snapshot_flight(env, include_evidence=False)
    restored = restore_flight(json.loads(json.dumps(snap)))
    assert snapshot_hash(snap) == snapshot_hash(snapshot_flight(restored, include_evidence=False))
    assert restored.t == 48.0 and restored.steps == 16
    assert restored.chain_state['transition'].source == env.chain_state['transition'].source
    assert restored.est.values == env.est.values
    assert restored.pred_valid == env.pred_valid
    assert restored.last_pred_t == env.last_pred_t
    assert np.array_equal(restored.field.s, env.field.s)


def test_controlled_surrogate_refusal_triggers_true_ocp_and_audit(cfg):
    from target_rl.chain import core
    from target_rl.v4r.actions import low_level_action
    from certified_flight.surrogate import OracleRequired
    env = _flight(cfg, True)
    controller = core(False)['env'].controller
    original = controller.predict
    called = [False]
    def reject_once(context, head):
        if not called[0]:
            called[0] = True
            raise OracleRequired('CONTROLLED_SURROGATE_REFUSAL', context, head)
        return original(context, head)
    controller.predict = reject_once
    try:
        env.step(low_level_action(env, action_manifest(cfg, True)[-1], cfg))
    finally:
        controller.predict = original
    stats = env._evidence_stats
    assert called[0] and env.t == 12.0 and not env.done
    assert stats['oracle_attempts'] == stats['oracle_accepted'] == 1
    assert stats['oracle_solver_calls']['pre'] >= 1
    assert stats['oracle_solver_calls']['post'] >= 1
    assert stats['channels']['TRUE_DUAL_OCP_ON_DEMAND'] == 1
    assert stats['nominal_audit_rejections'] == 0


def test_exclusive_execution_lock_releases_after_exception(tmp_path):
    from target_rl.joint_experiment import execution_lock
    with pytest.raises(ValueError, match='deliberate'):
        with execution_lock(tmp_path):
            with pytest.raises(RuntimeError, match='active'):
                with execution_lock(tmp_path):
                    pass
            raise ValueError('deliberate')
    with execution_lock(tmp_path):
        assert (tmp_path/'execution.lock').is_file()


def test_zero_advantage_labels_cannot_publish_random_stage(cfg):
    import copy
    local = copy.deepcopy(cfg)
    local['v4r']['min_labeled_scenarios'] = 5
    local['v4r']['hidden'] = [4, 4]
    parent = legacy_parent(local, False, 'zero-test')
    labels = []
    observation = {name: 0.0 for name, _ in NAMES_UNITS}
    for scenario in range(8):
        for action in action_manifest(local, False):
            labels.append(dict(schema='v4r-advantage-label/1', experiment_id='zero-test',
                               scenario_id=f'scenario_{scenario}', target_id='target',
                               case_id=f'case_{scenario}', snapshot_hash=f'snapshot_{scenario}',
                               parent_policy_hash=parent.identity,
                               action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                               action_id=action.action_id, baseline_action_id=5,
                               observation=observation, baseline=dict(G=0.0), advantage=0.0))
    stage = fit_stage(labels, parent, local, 17, steps=5)
    assert not stage['validation']['passed']
    with pytest.raises(ValueError, match='failed grouped validation'):
        from target_rl.v4r.learning import staged_parent
        staged_parent(parent, stage, local)
    labels[0]['parent_policy_hash'] = 'old-policy'
    with pytest.raises(ValueError, match='incompatible parent'):
        dataset(labels, parent, local)


def test_primary_comparison_resamples_whole_two_target_scenarios():
    from target_rl.v4r.report import _paired_effects
    cases = [dict(scenario_id=f'scenario_{i}', case_id=f'scenario_{i}_{j}')
             for i in range(512) for j in range(2)]
    ids = [case['case_id'] for case in cases]
    methods = {'strong_pc_morph': {key: dict(hit=False, G=0.0) for key in ids}}
    for seed in (17, 23, 41, 59, 83):
        methods[f'rl_morph_s{seed}'] = {key: dict(hit=True, G=1.0) for key in ids}
    result = _paired_effects(methods, cases, [17, 23, 41, 59, 83],
                             ('rl_morph_s{seed}', 'strong_pc_morph'), 200)
    assert result['mean_hit_difference'] == result['mean_G_difference'] == 1.0
    assert result['scenario_clusters'] == 512
    assert result['independent_fit_seeds'] == 5
    assert result['bonferroni_97_5pct_two_sided'] == [1.0, 1.0]


def test_final_figures_are_reproducible_and_bound_to_report(tmp_path):
    from target_rl.v4r.report import _plots

    seeds = [17, 23, 41, 59, 83]
    methods = ('legacy_fixed', 'strong_pc_fixed', 'legacy_morph', 'strong_pc_morph')
    summary = {name: dict(hit_rate=.2, mean_G=-.1) for name in methods}
    for mode in ('fixed', 'morph'):
        for seed in seeds:
            summary[f'rl_{mode}_s{seed}'] = dict(hit_rate=.25, mean_G=0.0)
    comparisons = [dict(mean_hit_difference=.05,
                        bonferroni_97_5pct_two_sided=[-.01, .11]) for _ in range(2)]
    first = _plots(tmp_path, summary, comparisons, seeds)
    assert first == _plots(tmp_path, summary, comparisons, seeds)
    assert len(first) == 2
    assert all((tmp_path/name).read_bytes().startswith(b'\x89PNG\r\n\x1a\n') for name in first)
