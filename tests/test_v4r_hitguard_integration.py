"""Frozen dual-head policy behavior and grouped-holdout isolation."""
from copy import deepcopy
import json

import numpy as np
import pytest

from target_rl.plan_identity import content_hash
from target_rl.v4r import hitguard_learning as H, learning as L, trust_learning as T
from target_rl.v4r.hitguard import expected_config
from target_rl.v4r.observation import NAMES_UNITS, Observation
from target_rl.v4r.rollout import initial_parent, parent_from_manifest


def constant_member():
    n, actions = len(NAMES_UNITS), 32
    bias = np.zeros((2, actions))
    bias[0, :2] = [2., 1.]
    bias[1, :2] = [-.1, .1]
    return dict(schema=H.MEMBER_SCHEMA, n_actions=actions,
                normalizer=dict(mean=[0.]*n, scale=[1.]*n),
                layers=[dict(weight=np.zeros((n, 2*actions)).tolist(), bias=bias.ravel().tolist())])


def stage_fixture(cfg, parent):
    n = len(NAMES_UNITS)
    stage = dict(schema=L.SCHEMA, parent_policy_hash=parent.identity,
                 experiment_id=parent.manifest['experiment_id'],
                 action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                 observation_names_units=[list(x) for x in NAMES_UNITS],
                 macro=deepcopy(cfg['macro']), start_rule=deepcopy(cfg['start_rule']),
                 reward=deepcopy(cfg['reward']), label_continuation=cfg['v4r']['label_continuation'],
                 label_hash='frozen-fixture', fit_seed=17, margin=.01, beta=1.,
                 members=[constant_member() for _ in range(5)],
                 hitguard=deepcopy(cfg['v4r']['hitguard']),
                 trust_guard=dict(schema='v4r-time-support/1', active_time_s=1152.,
                                  remaining_time_s=48., lower=[-1e10]*n, upper=[1e10]*n,
                                  fitting_groups=['fit']),
                 validation=dict(groups=['outer'], passed=True))
    stage['sha256'] = content_hash(stage)
    return stage


def complete_labels(parent, *, harmful=False):
    rng = np.random.default_rng(9)
    rows = []
    for i in range(64):
        x = np.zeros(len(NAMES_UNITS)) if harmful else rng.uniform(-.5, .5, len(NAMES_UNITS))
        x[3] = 48.
        baseline = dict(G=1., hit=True) if harmful else dict(G=-.5, hit=False)
        for target in ('F', 'M'):
            case = f's{i:03}_{target}'
            for action in range(32):
                candidate = dict(G=-1., hit=False)
                if not harmful and action == 1:
                    candidate = dict(G=1., hit=True)
                if action == 31:
                    candidate = deepcopy(baseline)
                rows.append(dict(schema='v4r-advantage-label/1', experiment_id=parent.manifest['experiment_id'],
                                 parent_policy_hash=parent.identity,
                                 action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                                 scenario_id=f's{i:03}', target_id=target, case_id=case, snapshot_hash=case,
                                 action_id=action, baseline_action_id=31,
                                 observation=dict(zip([n for n,_ in NAMES_UNITS], x)),
                                 baseline=deepcopy(baseline), candidate=candidate,
                                 advantage=candidate['G']-baseline['G']))
    return rows


def test_dual_head_frozen_policy_guard_and_reload():
    cfg = expected_config()
    parent = initial_parent(cfg, True, 'dual-head-frozen')
    stage = stage_fixture(cfg, parent)
    frozen = L.staged_parent(parent, stage, cfg)
    loaded = parent_from_manifest(cfg, json.loads(json.dumps(frozen.manifest)))
    for t in range(0, 1200, 48):
        obs = Observation(tuple(1200-t if j == 3 else 0. for j in range(len(NAMES_UNITS))))
        # Action 0 has larger G but a negative predicted hit difference.
        expected = 1 if t == 1152 else 31
        assert frozen.choose(obs) == loaded.choose(obs) == expected
    broken = deepcopy(stage)
    broken['members'][0]['schema'] = 'v4r-ensemble-member/1'
    broken['sha256'] = content_hash({k:v for k,v in broken.items() if k != 'sha256'})
    with pytest.raises(ValueError, match='head schema'):
        L.staged_parent(parent, broken, cfg)
    frozen_identity = frozen.identity
    stage['trust_guard']['lower'][0] = 1000.
    stage['members'][0]['layers'][0]['bias'] = [0.]*64
    obs = Observation(tuple(48. if j == 3 else 0. for j in range(len(NAMES_UNITS))))
    assert frozen.choose(obs) == loaded.choose(obs) == 1
    assert frozen.identity == frozen_identity


def test_outer_hit_and_return_targets_do_not_change_fit_or_margin():
    cfg = expected_config()
    parent = initial_parent(cfg, True, 'dual-head-group-isolation')
    labels = complete_labels(parent)
    stage = T.fit_stage(labels, parent, cfg, 1700, 1152., steps=20)
    outer = set(stage['validation']['groups'])
    changed = deepcopy(labels)
    for row in changed:
        if row['scenario_id'] in outer and row['action_id'] != 31:
            row['candidate'] = dict(G=-2., hit=False)
            row['advantage'] = -2.-row['baseline']['G']
    again = T.fit_stage(changed, parent, cfg, 1700, 1152., steps=20)
    assert stage['members'] == again['members']
    assert stage['margin'] == again['margin']
    assert stage['trust_guard'] == again['trust_guard']
    assert stage['validation']['candidates'] == again['validation']['candidates']
    assert stage['label_hash'] != again['label_hash']
    assert not again['validation']['passed']


def test_all_harmful_tuning_margins_reject_stage(monkeypatch):
    cfg = expected_config()
    parent = initial_parent(cfg, True, 'dual-head-tuning-reject')
    monkeypatch.setattr(H, 'fit_ensemble', lambda *a, **k:[constant_member() for _ in range(5)])
    stage = T.fit_stage(complete_labels(parent, harmful=True), parent, cfg, 1700, 1152., steps=20)
    candidates = stage['validation']['candidates']
    assert all(row['metrics']['net_hit_change'] < 0 for row in candidates[:-1])
    assert candidates[-1]['fallback'] == 'NO_NONHARMFUL_TUNING_MARGIN'
    assert candidates[-1]['metrics']['net_hit_change'] == 0
    assert candidates[-1]['metrics']['selected_nonparent'] == 0
    assert not stage['validation']['passed']
    with pytest.raises(ValueError, match='failed grouped validation'):
        L.staged_parent(parent, stage, cfg)
