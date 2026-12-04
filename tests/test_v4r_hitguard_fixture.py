"""The real continuation fixture must support both frozen network layouts."""
from copy import deepcopy
import json

import numpy as np
import pytest

from target_rl.plan_identity import content_hash
from target_rl.v4r.hitguard import expected_config
from target_rl.v4r.hitguard_learning import MEMBER_SCHEMA
from target_rl.v4r.learning import SCHEMA, staged_parent
from target_rl.v4r.observation import NAMES_UNITS, Observation
from target_rl.v4r.pcinit_early import expected_config as old_config
from target_rl.v4r.rollout import initial_parent, legacy_parent, parent_from_manifest
from target_rl.v4r.trust_checks import _constant_stage, continuation_times


@pytest.mark.parametrize('factory', [initial_parent, legacy_parent])
def test_actual_continuation_fixture_two_stages_and_json_restore(factory):
    cfg = expected_config()
    base = factory(cfg, True, 'hitguard-fixture-regression')
    parent_time, changed_time = continuation_times(cfg)
    assert (parent_time, changed_time) == (1152., 1056.)
    later_stage = _constant_stage(cfg, base, parent_time, 24)
    assert later_stage['hitguard'] == cfg['v4r']['hitguard']
    assert later_stage['hitguard'] is not cfg['v4r']['hitguard']
    actions = len(base.manifest['action_manifest'])
    for member in later_stage['members']:
        assert member['schema'] == MEMBER_SCHEMA
        assert member['n_actions'] == actions
        bias = np.asarray(member['layers'][0]['bias'])
        assert bias.shape == (2*actions,)
        np.testing.assert_array_equal(bias[actions:], np.zeros(actions))
        assert bias[24] == 1.
        assert np.count_nonzero(bias[:actions]) == 1
    parent = staged_parent(base, later_stage, cfg)
    candidate = staged_parent(parent, _constant_stage(cfg, parent, changed_time, 12), cfg)
    restored = parent_from_manifest(cfg, json.loads(json.dumps(candidate.manifest)))
    for t in range(0, 1200, 48):
        obs = Observation(tuple(1200.-t if i == 3 else 0. for i in range(len(NAMES_UNITS))))
        expected = 24 if t == parent_time else 12 if t == changed_time else base.choose(obs)
        assert candidate.choose(obs) == restored.choose(obs) == expected
    assert restored.identity == candidate.identity


def _original_single_head_fixture(cfg, parent, active_time, action):
    """Frozen pre-hitguard payload, retained only as a compatibility oracle."""
    features, actions = len(NAMES_UNITS), len(parent.manifest['action_manifest'])
    bias = np.zeros(actions)
    bias[action] = 1.
    member = dict(normalizer=dict(mean=[0.]*features, scale=[1.]*features),
                  layers=[dict(weight=np.zeros((features, actions)).tolist(), bias=bias.tolist())])
    stage = dict(schema=SCHEMA, parent_policy_hash=parent.identity,
                 experiment_id=parent.manifest['experiment_id'],
                 action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                 observation_names_units=[list(r) for r in NAMES_UNITS], macro=deepcopy(cfg['macro']),
                 start_rule=deepcopy(cfg['start_rule']), reward=deepcopy(cfg['reward']),
                 label_continuation=cfg['v4r']['label_continuation'], label_hash='engineering-synthetic',
                 fit_seed=17, margin=.01, beta=1., members=[deepcopy(member) for _ in range(5)],
                 trust_guard=dict(schema='v4r-time-support/1', active_time_s=float(active_time),
                                  remaining_time_s=1200.-active_time, lower=[-1e10]*features,
                                  upper=[1e10]*features, fitting_groups=['engineering-only']),
                 validation=dict(passed=True, groups=['engineering-outer'], candidates=[]))
    stage['sha256'] = content_hash(stage)
    return stage


@pytest.mark.parametrize('factory', [initial_parent, legacy_parent])
def test_old_profile_fixture_payload_is_unchanged(factory):
    cfg = old_config()
    parent = factory(cfg, True, 'old-fixture-regression')
    for active_time, action in ((1152., 24), (1056., 12)):
        actual = _constant_stage(cfg, parent, active_time, action)
        assert actual == _original_single_head_fixture(cfg, parent, active_time, action)
        parent = staged_parent(parent, actual, cfg)
