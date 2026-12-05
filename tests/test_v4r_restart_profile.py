from copy import deepcopy

import pytest

from target_rl import config
from target_rl.v4r.contracts import validate, split_manifest
from target_rl.v4r.decision_profile import expected_config as previous
from target_rl.v4r.restart_profile import expected_config
from target_rl.v4r import profiles
from target_rl.v4r.rollout import initial_parent, parent_from_manifest


def test_restart_changes_only_predeclared_seed_and_identity():
    cfg = expected_config()
    validate(cfg)
    assert config.load(config.ROOT/'configs/v4r_decision_restart_s23.yaml') == cfg
    old = previous()
    restored = deepcopy(cfg)
    restored['experiment']['tag'] = old['experiment']['tag']
    restored['v4r']['profile'] = old['v4r']['profile']
    restored['v4r']['training_seeds'] = old['v4r']['training_seeds']
    assert restored == old
    assert cfg['v4r']['training_seeds'] == [23]
    for field, value in [('training_seeds', [24]), ('acceptance_min_gain', 0.)]:
        changed = deepcopy(cfg)
        changed['v4r'][field] = value
        with pytest.raises(ValueError, match='frozen'):
            validate(changed)


def test_restart_preserves_actor_schedule_and_scenario_assignments():
    cfg, old = expected_config(), previous()
    for probe in (profiles.is_day, profiles.is_decision, profiles.is_terminal,
                  profiles.is_hitguard, profiles.is_trust, profiles.is_pcinit):
        assert probe(cfg) and probe(old)
    assert profiles.training_modes(cfg) == (True,)
    assert profiles.method_specs(cfg)[-1] == ('rl_morph_s23', True, 'rl', 23)
    splits = split_manifest(cfg)
    assert splits == split_manifest(old)
    for index in range(8):
        a = profiles.assignments(splits['splits']['train'], index, cfg)
        assert a == profiles.assignments(splits['splits']['train'], index, old)
        assert len(a) == 256
    assert profiles.profile_files(cfg)[0].endswith('PROTOCOL_RESTART_S23.md')


def test_restart_reloads_empty_strong_pc_parent_without_learned_weights():
    cfg = expected_config()
    parent = initial_parent(cfg, True, 'new-identity')
    assert parent.manifest['stages'] == []
    assert parent.manifest['initializer']['schema'] == 'v4r-strong-pc-initializer/1'
    assert parent.manifest == initial_parent(previous(), True, 'new-identity').manifest
    assert len(parent.manifest['action_manifest']) == 32
    assert parent_from_manifest(cfg, parent.manifest).identity == parent.identity
    assert parent.choose(None) == 31
