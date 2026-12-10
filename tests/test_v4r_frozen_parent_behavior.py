"""Small behavioral acceptance tests for frozen V4R parent continuations.

The flight and ensemble are deliberately tiny; the production policy loader,
score calculation, observation ordering, and rollout choice loop are exercised.
"""

from copy import deepcopy
import json

import numpy as np
import pytest

from target_rl import config
from target_rl.plan_identity import content_hash
from target_rl.v4r.learning import SCHEMA, _predict, scores, staged_parent
from target_rl.v4r.observation import NAMES_UNITS, Observation
from target_rl.v4r.rollout import legacy_parent, parent_from_manifest
import target_rl.v4r.rollout as rollout


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv('TARGET_RL_CONFIG', 'configs/v4r_full.yaml')
    config.load.cache_clear()
    value = config.load()
    yield value
    config.load.cache_clear()


def _observation(state):
    values = [0.0] * len(NAMES_UNITS)
    values[0] = float(state)
    return Observation(tuple(values))


def _frozen_parent(cfg):
    """Create a nonempty, validated synthetic stage with a state-dependent gate."""
    base = legacy_parent(cfg, False, 'frozen-parent-behavior')
    n_features = len(NAMES_UNITS)
    n_actions = len(base.manifest['action_manifest'])
    members = []
    for index in range(5):
        weight = np.zeros((n_features, n_actions))
        slope = 0.45 + 0.02 * index
        weight[0, 0], weight[0, 1] = -slope, slope
        bias = np.zeros(n_actions)
        bias[0], bias[1] = 0.20 + 0.01 * index, 0.20 - 0.01 * index
        members.append(dict(
            schema='v4r-ensemble-member/1', seed=100 + index,
            normalizer=dict(mean=[0.0] * n_features, scale=[1.0] * n_features),
            layers=[dict(weight=weight.tolist(), bias=bias.tolist())],
        ))
    stage = dict(
        schema=SCHEMA, parent_policy_hash=base.identity,
        experiment_id=base.manifest['experiment_id'],
        action_manifest_hash=content_hash(base.manifest['action_manifest']),
        observation_names_units=[list(item) for item in NAMES_UNITS],
        macro=deepcopy(cfg['macro']), start_rule=deepcopy(cfg['start_rule']),
        label_continuation=cfg['v4r']['label_continuation'],
        reward=deepcopy(cfg['reward']), label_hash='synthetic-behavior-fixture',
        fit_seed=17, margin=0.10, beta=0.5, members=members,
        validation=dict(groups=['fixture-group'], candidates=[], passed=True),
    )
    stage['sha256'] = content_hash(stage)
    return base, stage, staged_parent(base, stage, cfg)


def _decision_trace(parent, observations, cfg):
    stage = parent.manifest['stages'][0]
    base = legacy_parent(cfg, False, parent.manifest['experiment_id'])
    trace = []
    for observation in observations:
        baseline = base.choose(observation)
        x = np.asarray(observation.values)[None, :]
        a0 = np.asarray([baseline])
        members = [_predict(member, x, a0)[0].tolist() for member in stage['members']]
        score, mean, spread = scores(stage['members'], x, a0, stage['beta'])
        trace.append(dict(
            observation_order=observation.names,
            observation_values=observation.values,
            member_scores=members,
            conservative_score=score[0].tolist(),
            member_mean=mean[0].tolist(), member_spread=spread[0].tolist(),
            parent_action=baseline, final_action=parent.choose(observation),
        ))
    return trace


def test_nonempty_validated_stage_reload_preserves_complete_choice_trace(cfg, tmp_path):
    base, stage, deployed = _frozen_parent(cfg)
    assert stage['validation']['passed'] and stage['members']
    assert len(deployed.manifest['stages']) == 1
    observations = [_observation(-1), _observation(1), _observation(-0.25),
                    _observation(0.25), _observation(0)]
    before = _decision_trace(deployed, observations, cfg)

    path = tmp_path / 'policy.json'
    path.write_text(json.dumps(deployed.manifest, ensure_ascii=False), encoding='utf-8')
    restored = parent_from_manifest(cfg, json.loads(path.read_text(encoding='utf-8')))
    after = _decision_trace(restored, observations, cfg)

    assert restored.identity == deployed.identity
    assert before == after
    assert all(row['observation_order'] == tuple(name for name, _ in NAMES_UNITS)
               for row in after)
    assert all(len(row['member_scores']) == 5 for row in after)
    assert all(row['parent_action'] == base.choose(observations[0]) == 5 for row in after)
    assert [row['final_action'] for row in after] == [0, 1, 0, 1, 0]


def test_candidate_changed_state_reselects_frozen_parent_next_macro(cfg, monkeypatch):
    _, _, trained = _frozen_parent(cfg)
    frozen = parent_from_manifest(cfg, json.loads(json.dumps(trained.manifest)))

    class FakeFlight:
        def __init__(self, state):
            self.state = float(state)
            self.t = 0.0
            self.done = False
            self.G = None
            self.phys = False

    def restore(snapshot, evidence_path=None, metadata=None):
        return FakeFlight(snapshot['state'])

    def execute(env, action, _cfg, decisions):
        if action.action_id == 2:
            env.state = 1.0
        decisions.append(dict(t=env.t, action_id=action.action_id))
        env.t += 48.0
        if env.t >= 144.0:
            env.done = True
            env.G = env.state

    monkeypatch.setattr(rollout, 'restore_flight', restore)
    monkeypatch.setattr(rollout, 'observe', lambda env: _observation(env.state))
    monkeypatch.setattr(rollout, 'execute_macro', execute)
    monkeypatch.setattr(rollout, 'flight_result',
                        lambda env, wall_s: dict(G=env.G, t_end=env.t, wall_s=wall_s))
    monkeypatch.setattr(rollout, 'validate_outcome', lambda result, context, cfg: None)
    monkeypatch.setattr(rollout, 'close_evidence', lambda env: None)

    snapshot = dict(attributes=dict(morph=False), state=-1.0)
    baseline = rollout.run_from_snapshot(snapshot, frozen, cfg)
    candidate = rollout.run_from_snapshot(snapshot, frozen, cfg, override_action_id=2)

    assert [row['action_id'] for row in baseline['choices']] == [0, 0, 0]
    assert [row['parent_action_id'] for row in baseline['choices']] == [0, 0, 0]
    assert [row['action_id'] for row in candidate['choices']] == [2, 1, 1]
    assert [row['parent_action_id'] for row in candidate['choices']] == [0, 1, 1]
    assert candidate['choices'][1]['observation']['altitude'] == 1.0
    assert baseline['choices'][1]['observation']['altitude'] == -1.0
    assert candidate['decisions'][1]['action_id'] == 1
