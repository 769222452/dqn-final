"""Regressions for frozen target visits and fit-seed data consumption."""

from collections import Counter

import pytest

from target_rl import config
from target_rl.plan_identity import SCHEMA, content_hash
from target_rl.v4r import store as store_module
from target_rl.v4r.actions import action_manifest
from target_rl.v4r.learning import dataset
from target_rl.v4r.observation import NAMES_UNITS
from target_rl.v4r.rollout import legacy_parent
from target_rl.v4r.runner import (_consumed_tables, _probe_assignments,
                                   _round_times, _selected_batch)
from target_rl.v4r.store import V4RStore


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setenv('TARGET_RL_CONFIG', 'configs/v4r_full.yaml')
    config.load.cache_clear()
    value = config.load()
    yield value
    config.load.cache_clear()


def _cases(n):
    return [dict(case_id=f'case_{i:03d}_{suffix}', scenario_id=f'scenario_{i:03d}',
                 target_id=f'target_{suffix}_{i:03d}', stratum=stratum)
            for i in range(n)
            for suffix, stratum in (('F', 'sampled_fixed_hull_inside'),
                                    ('M', 'sampled_fixed_hull_outside'))]


def test_twelve_rounds_rotate_targets_and_macro_times(cfg):
    cases = _cases(128)
    by_scenario = {}
    for index in range(12):
        batch = _selected_batch(cases, index, cfg)
        assert len(batch) == 32
        assert len({row['scenario_id'] for row in batch}) == 32
        assert Counter(row['stratum'] for row in batch) == {
            'sampled_fixed_hull_inside': 16, 'sampled_fixed_hull_outside': 16}
        times = _round_times(index, cfg)
        assert len(times) == 5 and len(set(times)) == 5
        for row in batch:
            by_scenario.setdefault(row['scenario_id'], []).append((index, row['stratum'], tuple(times)))
    assert len(by_scenario) == 128
    for visits in by_scenario.values():
        assert [item[0] for item in visits[1:]] == [visits[0][0] + 4, visits[0][0] + 8]
        assert visits[0][1] == visits[2][1] != visits[1][1]
        assert visits[0][2] != visits[1][2]


def test_probe_is_prebalanced_by_target_and_time():
    assignments = _probe_assignments(_cases(16))
    assert len(assignments) == 12
    assert len({case['scenario_id'] for case, _ in assignments}) == 12
    for t in (0., 576., 1152.):
        block = [case for case, time in assignments if time == t]
        assert Counter(case['stratum'] for case in block) == {
            'sampled_fixed_hull_inside': 2, 'sampled_fixed_hull_outside': 2}


def test_future_shared_state_is_excluded_from_this_seed_fit(tmp_path, cfg, monkeypatch):
    manifest = dict(schema=SCHEMA, study='fit-seed-cache-boundary')
    manifest['id'] = content_hash(manifest)
    parent = legacy_parent(cfg, False, manifest['id'])
    shared = V4RStore(tmp_path, manifest, cfg, False)
    seen = []
    monkeypatch.setattr(store_module, 'validate_payload', lambda value, **_: value)
    monkeypatch.setattr(shared.store, 'states', lambda: [
        dict(case='current_'+parent.identity, t=0., parent_policy_hash=parent.identity),
        dict(case='future_'+parent.identity, t=48., parent_policy_hash=parent.identity)])
    def read_state(case, t):
        seen.append((case, t))
        return dict(case=case, t=t, parent_policy_hash=parent.identity)
    monkeypatch.setattr(shared.store, 'read_state', read_state)
    monkeypatch.setattr(shared.store, 'state_status',
                        lambda case, t: dict(labels_complete=True))
    monkeypatch.setattr(shared.store, 'read_plan',
                        lambda case, t, action: {'row': dict(case=case, t=t, action_id=action)})
    rows = shared.labels_for_parent(parent, allowed_states=[('current', 0.)])
    assert len(rows) == len(action_manifest(cfg, False))
    assert {row['case'] for row in rows} == {'current_'+parent.identity}
    assert seen == [('current_'+parent.identity, 0.)]


def _labels(cfg, parent, case_id, t):
    observation = {name: 0. for name, _ in NAMES_UNITS}
    baseline = dict(G=0.3, hit=False, reason='END', t_end=1200., range_km=1000.,
                    V_end=1000., failure_category='COMPLETED_MISS')
    rows = []
    for action in action_manifest(cfg, False):
        row = dict(schema='v4r-advantage-label/1', experiment_id='study-identity',
                   scenario_id=case_id, target_id=case_id+'_F', case_id=case_id,
                   snapshot_hash=content_hash([case_id, t]),
                   parent_policy_hash=parent.identity,
                   action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                   action_id=action.action_id, baseline_action_id=5,
                   observation=observation, advantage=0. if action.action_id == 5 else .01,
                   baseline=baseline, candidate=baseline, t=float(t))
        row['scientific_label_sha256'] = content_hash(row)
        row['full_record_sha256'] = content_hash([case_id, action.action_id, 'timing-A'])
        rows.append(row)
    return rows


def test_consumption_and_fit_hash_ignore_cache_order_and_timing(cfg):
    parent = legacy_parent(cfg, False, 'study-identity')
    manifest = dict(id='study-identity')
    first = _labels(cfg, parent, 'case_A', 0.)
    future = _labels(cfg, parent, 'case_B', 48.)
    round_zero = _consumed_tables(first, parent, manifest, cfg, 23, False, 0, 'schedule0')
    assert round_zero['consumed_states'] == 1
    assert round_zero['label_set_hash'] == dataset(first, parent, cfg)['label_hash']
    reordered = list(reversed(first))
    for row in reordered:
        row['full_record_sha256'] = content_hash([row['case_id'], row['action_id'], 'timing-B'])
    repeated = _consumed_tables(reordered, parent, manifest, cfg, 23, False, 0, 'schedule0')
    assert repeated == round_zero
    assert dataset(reordered, parent, cfg)['label_hash'] == round_zero['label_set_hash']
    later = _consumed_tables(reordered+future, parent, manifest, cfg, 23, False, 3, 'schedule3')
    assert later['consumed_states'] == 2
    assert later['label_set_hash'] != round_zero['label_set_hash']
