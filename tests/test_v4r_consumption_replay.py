"""Completed API rounds must retain every frozen source label on resume."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from target_rl import config
from target_rl.plan_identity import IdentityMismatch, SCHEMA, content_hash
from target_rl.v4r import runner
from target_rl.v4r.actions import action_manifest
from target_rl.v4r.learning import SCHEMA as STAGE_SCHEMA, staged_parent
from target_rl.v4r.observation import NAMES_UNITS
from target_rl.v4r.rollout import legacy_parent
from target_rl.v4r.store import V4RStore


def _terminal():
    return dict(G=-.5, t_end=1200.0, range_km=1000.0, V_end=1000.0,
                dD_km=10.0, dV_mps=0.0, reason='END', hit=False,
                failure_category='COMPLETED_MISS', exception=None)


def test_completed_round_rechecks_frozen_label_files_without_physical_rerun(tmp_path, monkeypatch):
    monkeypatch.setenv('TARGET_RL_CONFIG', 'configs/v4r_full.yaml')
    config.load.cache_clear()
    cfg = config.load()
    manifest = dict(schema=SCHEMA, study='round-source-replay')
    manifest['id'] = content_hash(manifest)
    parent = legacy_parent(cfg, False, manifest['id'])
    case = dict(case_id='case_001', scenario_id='scenario_001', target_id='target_F')
    state_case = f'{case["case_id"]}_{parent.identity}'
    snapshot = dict(state='frozen-state')
    frozen_hash = content_hash(snapshot)
    store = V4RStore(tmp_path / 'training', manifest, cfg, False)
    store.store.register_state(state_case, 0.0, frozen_hash,
                               scenario_id=case['scenario_id'], target_id=case['target_id'],
                               parent_policy_hash=parent.identity, checkpoint=snapshot)
    for action in action_manifest(cfg, False):
        outcome = _terminal()
        label = dict(schema='v4r-advantage-label/1', experiment_id=manifest['id'],
                     scenario_id=case['scenario_id'], target_id=case['target_id'],
                     case_id=case['case_id'], snapshot_hash=frozen_hash,
                     parent_policy_hash=parent.identity,
                     action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                     action_id=action.action_id, baseline_action_id=5,
                     observation={name: 0.0 for name, _ in NAMES_UNITS},
                     advantage=0.0, baseline=outcome, candidate=outcome)
        store.store.write_plan(state_case, 0.0, action.action_id, label)

    monkeypatch.setattr(runner, '_selected_batch', lambda *_: [case])
    monkeypatch.setattr(runner, '_round_times', lambda *_: [0.0])
    calls = []

    def fake_label_batch(*_):
        calls.append('physical-work')
        return dict(reached=[dict(case_id=case['case_id'],
                                  scenario_id=case['scenario_id'],
                                  target_id=case['target_id'], t=0.0)])

    monkeypatch.setattr(runner, '_label_batch', fake_label_batch)

    class Budget:
        def stop(self):
            return False

    args = (tmp_path, manifest, cfg, dict(splits=dict(train=[], acceptance=[])),
            17, False, 1, 1, Budget())
    try:
        _, initial = runner.train_rounds(*args)
        assert initial[0]['reason'] == 'INSUFFICIENT_SCENARIOS'
        _, intact = runner.train_rounds(*args)
        assert intact == initial
        assert calls == ['physical-work']

        # A prior completed marker must not hide a missing consumed action.
        lost = store.store._plan_path(state_case, 0.0, 2)
        Path(lost).unlink()
        with pytest.raises(IdentityMismatch, match='Incomplete V4R action tables'):
            runner.train_rounds(*args)
        assert calls == ['physical-work']
    finally:
        config.load.cache_clear()


def _synthetic_stage(cfg, parent):
    members = [dict(schema='v4r-ensemble-member/1', seed=17,
                    normalizer=dict(mean=[0.0]*len(NAMES_UNITS),
                                    scale=[1.0]*len(NAMES_UNITS)),
                    layers=[dict(weight=[[0.0]*6 for _ in NAMES_UNITS],
                                 bias=[0.0]*6)])]
    stage = dict(schema=STAGE_SCHEMA, parent_policy_hash=parent.identity,
                 experiment_id=parent.manifest['experiment_id'],
                 action_manifest_hash=content_hash(parent.manifest['action_manifest']),
                 observation_names_units=[list(row) for row in NAMES_UNITS],
                 macro=deepcopy(cfg['macro']), start_rule=deepcopy(cfg['start_rule']),
                 label_continuation=cfg['v4r']['label_continuation'],
                 reward=deepcopy(cfg['reward']), label_hash='synthetic-gate-replay',
                 fit_seed=17, margin=0.0, beta=1.0, members=members,
                 validation=dict(groups=['synthetic'], candidates=[], passed=True))
    stage['sha256'] = content_hash(stage)
    return stage


@pytest.mark.parametrize('gate_kind', ['train', 'acceptance'])
@pytest.mark.parametrize('mutation', ['missing', 'tampered'])
def test_completed_gate_reopens_original_flights_without_rerun(
        tmp_path, monkeypatch, gate_kind, mutation):
    monkeypatch.setenv('TARGET_RL_CONFIG', 'configs/v4r_full.yaml')
    config.load.cache_clear()
    cfg = config.load()
    manifest = dict(schema=SCHEMA, study='round-gate-replay')
    manifest['id'] = content_hash(manifest)
    parent = legacy_parent(cfg, False, manifest['id'])
    stage = _synthetic_stage(cfg, parent)
    candidate = staged_parent(parent, stage, cfg)
    train_case = dict(case_id='train_case', scenario_id='train_scenario', target_id='train_target')
    accept_case = dict(case_id='accept_case', scenario_id='accept_scenario', target_id='accept_target')
    training, acceptance = [train_case], [accept_case]
    store = V4RStore(tmp_path / 'training', manifest, cfg, False)

    def terminal(score):
        # Keep the synthetic ranking but give each miss a matching log-tolerance return.
        reward = score - 1.
        return dict(_terminal(), G=reward, dD_km=5. * 2.**(-2.*reward),
                    physical_violation=False, total_failure=False)

    def save_flight(case, policy, G):
        key = dict(case=case['case_id'], method='policy', policy_hash=policy.identity,
                   evidence=False, morph=False)
        row = dict(schema='v4r-full-flight/1', key=key,
                   outcome=dict(result=terminal(G)))
        store.store.write_result('flights', key, row, content_hash(key))
        return store.store.folder / 'results' / 'flights' / (content_hash(key)+'.json')

    save_flight(train_case, parent, 0.2)
    train_candidate_path = save_flight(train_case, candidate,
                                       0.4 if gate_kind == 'acceptance' else 0.1)
    base_train = {train_case['case_id']: terminal(0.2)}
    cand_train = {train_case['case_id']: terminal(0.4 if gate_kind == 'acceptance' else 0.1)}
    train_gate = runner._paired_gate(base_train, cand_train, 0.0)
    acceptance_gate = None
    accept_candidate_path = None
    if gate_kind == 'acceptance':
        save_flight(accept_case, parent, 0.1)
        accept_candidate_path = save_flight(accept_case, candidate, 0.3)
        acceptance_gate = runner._paired_gate(
            {accept_case['case_id']: terminal(0.1)},
            {accept_case['case_id']: terminal(0.3)},
            float(cfg['v4r']['acceptance_min_gain']))

    monkeypatch.setattr(runner, '_selected_batch', lambda *_: [train_case])
    monkeypatch.setattr(runner, '_round_times', lambda *_: [0.0])
    monkeypatch.setattr(runner, '_label_batch',
                        lambda *_: pytest.fail('completed round relaunched labels'))
    monkeypatch.setattr(runner, '_flight_pairs',
                        lambda *_args, **_kwargs: pytest.fail('completed gate relaunched flights'))
    path = runner._round_path(tmp_path, 17, False, 0)
    schedule = dict(schema='v4r-seed-round-schedule/1', experiment_id=manifest['id'],
                    fit_seed=17, morph=False, index=0, parent_policy_hash=parent.identity,
                    assignments=[dict(case_id=train_case['case_id'],
                                      scenario_id=train_case['scenario_id'],
                                      target_id=train_case['target_id'], times=[0.0])])
    schedule['sha256'] = content_hash(schedule)
    runner._write_once(path.with_name('schedule_00.json'), schedule)
    consumption = runner._consumed_tables([], parent, manifest, cfg, 17, False, 0,
                                          schedule['sha256'])
    runner._write_once(path.with_name('consumption_00.json'), consumption)
    row = dict(schema='v4r-api-round/1', experiment_id=manifest['id'],
               fit_seed=17, morph=False, index=0, parent_policy_hash=parent.identity,
               sample_schedule_sha256=schedule['sha256'],
               consumption_sha256=consumption['sha256'],
               consumed_label_hash=consumption['label_set_hash'], label_work=dict(reached=[]),
               labels_current_parent=0, independent_scenarios=0, candidate_stage=stage,
               train_gate=train_gate, acceptance_gate=acceptance_gate,
               accepted=bool(acceptance_gate and acceptance_gate['accepted']),
               reason='ACCEPTED' if acceptance_gate else 'FULL_TRAIN_GATE',
               completed_at='synthetic-fixture')
    row['sha256'] = content_hash(row)
    runner._write_once(path, row)

    class Budget:
        def stop(self):
            pytest.fail('completed round checked budget for new work')

    args = (tmp_path, manifest, cfg,
            dict(splits=dict(train=training, acceptance=acceptance)),
            17, False, 1, 1, Budget())
    try:
        _, replayed = runner.train_rounds(*args)
        assert replayed == [row]

        target = train_candidate_path if gate_kind == 'train' else accept_candidate_path
        if mutation == 'missing':
            target.unlink()
            message = 'Completed V4R flight is missing'
        else:
            wrapped = json.loads(target.read_text(encoding='utf-8'))
            wrapped['result']['outcome']['result'] = terminal(.5)
            wrapped['result_sha256'] = content_hash(wrapped['result'])
            target.write_text(json.dumps(wrapped), encoding='utf-8')
            message = 'Saved V4R '+gate_kind+' gate differs from original flights'
        with pytest.raises(IdentityMismatch, match=message):
            runner.train_rounds(*args)
    finally:
        config.load.cache_clear()
