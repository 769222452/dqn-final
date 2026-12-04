"""Regression checks for joint return/hit gradients and frozen decisions."""
from copy import deepcopy
import json

import numpy as np
import pytest

from target_rl import config
from target_rl.plan_identity import content_hash
from target_rl.v4r import hitguard_learning as H
from target_rl.v4r.actions import action_manifest
from target_rl.v4r.observation import NAMES_UNITS
from target_rl.v4r.rollout import initial_parent


def test_joint_gradient_matches_finite_differences():
    rng = np.random.default_rng(49)
    params = [(rng.normal(size=(2, 3)) * .2, rng.normal(size=3) * .1),
              (rng.normal(size=(3, 6)) * .2, rng.normal(size=6) * .1)]
    x = rng.normal(size=(4, 2))
    g, h = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    a0 = np.array([0, 2, 1, 0])
    g[np.arange(4), a0] = h[np.arange(4), a0] = 0.
    _, gradient = H.differential_loss_grad(params, x, g, h, a0, .003)
    eps = 1e-6
    for layer in range(len(params)):
        for part in range(2):
            for index in np.ndindex(params[layer][part].shape):
                plus, minus = deepcopy(params), deepcopy(params)
                plus[layer][part][index] += eps
                minus[layer][part][index] -= eps
                high = H.differential_loss_grad(plus, x, g, h, a0, .003)[0]
                low = H.differential_loss_grad(minus, x, g, h, a0, .003)[0]
                assert gradient[layer][part][index] == pytest.approx((high-low)/(2*eps), abs=1e-8)


def test_hit_guard_discards_predicted_loss_and_falls_back_to_parent():
    score = np.array([[9., 2., 0.], [9., 2., 0.], [0., 0., 0.]])
    hit = np.array([[-.1, .02, 0.], [-.1, -.02, 0.], [.1, .2, 0.]])
    parent = np.array([2, 2, 2])
    assert H.choose(score, hit, parent).tolist() == [1, 2, 2]
    assert H.choose(score, hit, parent, margin=3.).tolist() == [2, 2, 2]


def test_member_serialization_preserves_both_heads_and_group_separation():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 3))
    groups = np.repeat([f'g{i}' for i in range(10)], 2)
    parent = np.arange(20) % 3
    g = rng.normal(size=(20, 3))
    h = rng.integers(-1, 2, size=(20, 3)).astype(float)
    g[np.arange(20), parent] = h[np.arange(20), parent] = 0.
    member = H.fit_member(x, g, h, parent, groups, 17, hidden=(4, 4), steps=20)
    boot, oob = set(member['bootstrap_groups']), set(member['oob_groups'])
    assert not boot & oob
    assert boot | oob == set(groups)
    indices = np.concatenate([np.flatnonzero(groups == group) for group in member['bootstrap_groups']])
    np.testing.assert_array_equal(member['normalizer']['mean'], x[indices].mean(axis=0))
    restored = json.loads(json.dumps(member))
    before, after = H.scores([member] * 5, x, parent), H.scores([restored] * 5, x, parent)
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[np.arange(len(x)), parent], 0.)


def labels_fixture():
    cfg = config.load(config.ROOT/'configs/v4r_pcinit_early_no_lookahead.yaml')
    parent = initial_parent(cfg, True, 'joint-head-test')
    options = action_manifest(cfg, True)
    rows = []
    for action in options:
        hit = action.action_id != 0
        result = dict(G=1. if hit else -.25, hit=hit)
        rows.append(dict(schema='v4r-advantage-label/1', experiment_id='joint-head-test',
                         scenario_id='s1', target_id='F', case_id='s1_F', snapshot_hash='snapshot',
                         parent_policy_hash=parent.identity,
                         action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                         action_id=action.action_id, baseline_action_id=31,
                         observation={n:0. for n,_ in NAMES_UNITS},
                         baseline=dict(G=1., hit=True), candidate=result,
                         advantage=result['G']-1.))
    return cfg, parent, rows


def test_joint_dataset_validates_observed_hit_and_original_return():
    cfg, parent, labels = labels_fixture()
    d = H.dataset(labels, parent, cfg)
    assert d['H'].shape == (1, 32)
    assert d['H'][0, 0] == -1 and d['H'][0, 31] == 0
    with pytest.raises(ValueError, match='Incomplete macro action table'):
        H.dataset(labels[:-1], parent, cfg)
    wrong = deepcopy(labels)
    wrong[0]['candidate']['hit'] = True
    with pytest.raises(ValueError, match='contradicts'):
        H.dataset(wrong, parent, cfg)
    wrong = deepcopy(labels)
    wrong[31]['candidate']['hit'] = False
    with pytest.raises(ValueError, match='parent hit'):
        H.dataset(wrong, parent, cfg)
    wrong = deepcopy(labels)
    wrong[0]['advantage'] -= .1
    with pytest.raises(ValueError, match='terminal returns'):
        H.dataset(wrong, parent, cfg)
