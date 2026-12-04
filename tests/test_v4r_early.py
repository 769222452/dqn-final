"""Earlier clocks preserve full action coverage, budget, old identity and deployment."""
from copy import deepcopy
import json
import pytest

from target_rl import config
from target_rl.v4r.pcinit_early import expected_config
from target_rl.v4r.pcinit import expected_config as previous_config
from target_rl.v4r.contracts import validate, split_manifest, expected_work
from target_rl.v4r.profiles import assignments, profile_files, method_specs
from target_rl.v4r.actions import action_manifest
from target_rl.v4r.rollout import initial_parent, parent_from_manifest
from target_rl.v4r.learning import staged_parent
from target_rl.v4r.trust_checks import _constant_stage
from target_rl.v4r.observation import Observation, NAMES_UNITS


def test_earlier_profile_changes_only_clocks_identity_and_sealed_scenes():
    cfg = expected_config(); old = previous_config()
    validate(cfg); validate(old)
    assert cfg == config.load(config.ROOT/'configs/v4r_pcinit_early_no_lookahead.yaml')
    reverted = deepcopy(cfg)
    reverted['experiment']['tag'] = old['experiment']['tag']
    for field in ('profile', 'splits', 'trust'):
        reverted['v4r'][field] = deepcopy(old['v4r'][field])
    assert reverted == old
    assert cfg['v4r']['trust'] == dict(old['v4r']['trust'],
        decision_times_s=[1152, 1056, 960, 864, 768, 672, 576, 480])
    assert action_manifest(cfg, True) == action_manifest(old, True)
    assert action_manifest(cfg, False) == action_manifest(old, False)
    assert method_specs(cfg) == method_specs(old)
    assert profile_files(cfg) != profile_files(old)
    work = expected_work(cfg)
    assert work['maximum_alternative_suffixes'] == 128*31*8
    assert work['final_test_flights'] == 640
    bad = deepcopy(cfg); bad['v4r']['trust']['decision_times_s'][-1] = 432
    with pytest.raises(ValueError): validate(bad)
    bad = deepcopy(cfg); bad['v4r']['acceptance_min_gain'] = 0.
    with pytest.raises(ValueError): validate(bad)


def test_earlier_schedule_retains_paired_scene_groups_and_new_test_seeds():
    cfg = expected_config(); splits = split_manifest(cfg)['splits']
    assert {c['scenario']['seed'] for c in splits['acceptance']} == set(range(31000,31128))
    assert {c['scenario']['seed'] for c in splits['test']} == set(range(32000,32064))
    for index, clock in enumerate(cfg['v4r']['trust']['decision_times_s']):
        scheduled = assignments(splits['train'], index, cfg)
        assert clock % 48 == 0
        assert len(scheduled) == 128
        assert len({r['scenario_id'] for r in scheduled}) == 64
        assert all(r['times'] == [float(clock)] for r in scheduled)
        for scene in {r['scenario_id'] for r in scheduled}:
            assert len({r['target_id'] for r in scheduled if r['scenario_id'] == scene}) == 2


def test_earlier_stage_reload_only_changes_its_own_macro_boundary():
    cfg = expected_config(); parent = initial_parent(cfg, True, 'early-test')
    learned = staged_parent(parent, _constant_stage(cfg, parent, 576., 24), cfg)
    restored = parent_from_manifest(cfg, json.loads(json.dumps(learned.manifest)))
    assert restored.identity == learned.identity
    def at(t):
        return Observation(tuple(1200.-t if i == 3 else 0. for i in range(len(NAMES_UNITS))))
    assert restored.choose(at(576.)) == 24
    assert restored.choose(at(528.)) == 31
    assert restored.choose(at(624.)) == 31
    with pytest.raises(ValueError):
        parent_from_manifest(previous_config(), learned.manifest)


def test_certified_continuation_fixtures_use_current_deployment_clocks():
    from target_rl.v4r.trust_checks import continuation_times
    for cfg, expected in ((previous_config(), (1152., 1104.)),
                          (expected_config(), (1152., 1056.))):
        parent_time, changed_time = continuation_times(cfg)
        assert (parent_time, changed_time) == expected
        parent = initial_parent(cfg, True, 'fixture-regression')
        parent = staged_parent(parent, _constant_stage(cfg, parent, parent_time, 24), cfg)
        candidate = staged_parent(parent, _constant_stage(cfg, parent, changed_time, 12), cfg)
        restored = parent_from_manifest(cfg, json.loads(json.dumps(candidate.manifest)))
        for clock, action in ((changed_time, 12), (parent_time, 24)):
            obs = Observation(tuple(1200.-clock if i == 3 else 0.
                                    for i in range(len(NAMES_UNITS))))
            assert restored.choose(obs) == action
    # Do not fix the old fixture by accepting an unconfigured deployment time.
    cfg = expected_config(); parent = initial_parent(cfg, True, 'guard-regression')
    with pytest.raises(ValueError):
        staged_parent(parent, _constant_stage(cfg, parent, 1104., 12), cfg)
    bad = deepcopy(cfg); bad['v4r']['trust']['decision_times_s'] = [1152., 1103.]
    with pytest.raises(ValueError): continuation_times(bad)
