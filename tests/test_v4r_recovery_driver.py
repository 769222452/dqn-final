"""Pilot selection and no-overwrite evidence contract."""
import importlib.util
import gzip
import json
from pathlib import Path

import pytest


PATH = (Path(__file__).resolve().parents[1]/'experiments/v4r/'
        'recovery_20261211/driver.py')
SPEC = importlib.util.spec_from_file_location('v4r_recovery_pilot_driver', PATH)
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def test_selection_uses_only_archived_training_outcomes_and_preserves_strata():
    cases, flights = [], []
    for seed in range(80000, 80040):
        for stratum in 'FM':
            case_id = f'ld_{seed}_{stratum}'
            name = f'target_{case_id}'
            cases.append(dict(case_id=case_id, scenario_id=f'L2_{seed}',
                              target_id=name, stratum=stratum,
                              scenario=dict(level='L2', seed=seed, k_lift=.7+(seed-80000)/100,
                                            k_drag=1.),
                              target=dict(name=name, range_km=2100., speed_mps=1100.)))
            success = seed % 4 == 0
            flights.append(dict(case=case_id, category='COMPLETED_HIT' if success else
                                'CERTIFICATION_REJECTED', hit=success))
    chosen = DRIVER.select_cases(cases, flights)
    assert len(chosen) == 24
    assert len({row['case']['case_id'] for row in chosen}) == 24
    for stratum in 'FM':
        group = [row for row in chosen if row['case']['case_id'].endswith('_'+stratum)]
        assert sum(row['historical_hit'] for row in group) == 4
        assert sum(not row['historical_hit'] for row in group) == 8
    assert all(80000 <= row['case']['scenario']['seed'] <= 80039 for row in chosen)


def test_result_write_is_idempotent_but_never_overwrites_changed_content(tmp_path):
    path = tmp_path/'evidence.json'
    assert DRIVER._write_once(path, {'value': 1}) is True
    assert DRIVER._write_once(path, {'value': 1}) is False
    with pytest.raises(FileExistsError, match='differs'):
        DRIVER._write_once(path, {'value': 2})


def test_energy_trace_handles_zero_duration_certification_rejection(tmp_path, monkeypatch):
    evidence = tmp_path/'parent_steps.jsonl.gz'
    case = dict(case_id='ld_80000_F', target={'range_km': 2000., 'speed_mps': 1200.})
    records = [
        dict(kind='header', metadata={'experiment_id': 'pilot'},
             initial_state={'target': case['target'], 'attributes': {'s0': 0.}}),
        dict(kind='decision', before={'t': 0., 'x': [0.]}, t_end=3., x_end=[3.]),
        dict(kind='decision', before={'t': 3., 'x': [3.]}, t_end=3., x_end=[3.]),
    ]
    with gzip.open(evidence, 'wt', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record)+'\n')
    monkeypatch.setattr(DRIVER, '_margin', lambda t, x, s0, case, cfg: dict(
        t_s=t, range_margin_km=1., speed_margin_mps=1.))
    trace = DRIVER._parent_energy_trace(evidence, case, {}, 'pilot')
    assert [row['t_s'] for row in trace['states']] == [0., 3.]


def test_certified_suffix_budget_counts_unresolved_attempt_and_blocks_parallel_pair(tmp_path,
                                                                                      monkeypatch):
    case = tmp_path/'cases'/'ld_80000_F'
    case.mkdir(parents=True)
    (case/'baseline_48_steps.jsonl.gz').write_bytes(b'incomplete')
    (case/'baseline_48.json').write_text('{}', encoding='utf-8')
    (case/'pair_48_00_steps.jsonl.gz').write_bytes(b'incomplete')
    assert DRIVER._global_suffix_count(tmp_path) == 2
    monkeypatch.setattr(DRIVER, '_pair_locked', lambda *args: 7)
    assert DRIVER.pair(tmp_path, 'ld_80000_F', 1) == 7
    assert not (tmp_path/'.certified_suffix_lock').exists()
    (tmp_path/'.certified_suffix_lock').mkdir()
    with pytest.raises(FileExistsError, match='already active'):
        DRIVER.pair(tmp_path, 'ld_80000_F', 1)


def test_energy_margin_records_altitude_domain_exit_without_claiming_reachability():
    cfg = {'mission': {'limits': {'altitude_m': [25_000.]}}}
    row = DRIVER._margin(99., [24_999., 1000., 0., 2000.], 1000., {}, cfg)
    assert row['status'] == 'OUTSIDE_ALTITUDE_DOMAIN'
    assert row['range_margin_km'] is None
    assert row['speed_margin_mps'] is None


def test_cached_nominal_screen_requires_frozen_candidate_rank(monkeypatch):
    monkeypatch.setattr(DRIVER, 'candidate_in_deployed_box', lambda *args: None)
    state = {'id': 'state', 'snapshot_hash': 'snapshot'}
    policy = {'sha256': 'policy'}
    manifest = {'id': 'pilot'}
    tested = [dict(name='A', plan=[1.], complete=True, feasible=True, terminal_score=2.),
              dict(name='B', plan=[2.], complete=True, feasible=True, terminal_score=1.)]
    row = dict(schema='v4r-nominal-recovery-screen/1', experiment_id='pilot',
               state_id='state', snapshot_hash='snapshot', parent_policy_sha256='policy',
               certified=False, screening={'tested': tested},
               candidate_plan=[1.], candidate_plans=[[1.], [2.]])
    row['id'] = DRIVER.content_hash(row)
    with pytest.raises(ValueError, match='top-ranked'):
        DRIVER._check_screen(row, state, policy, manifest)


def test_cached_result_must_match_certified_gzip_outcome(tmp_path):
    path = tmp_path/'suffix.jsonl.gz'
    result = dict(G=0.4, hit=False, t_end=900., reason='NOT_CERTIFIED',
                  failure_category='CERTIFICATION_REJECTED', range_km=1000., V_end=1300.)
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(kind='header', metadata={'experiment_id': 'pilot'}))+'\n')
        stream.write(json.dumps(dict(kind='outcome', **result))+'\n')
    assert DRIVER._check_evidence_outcome(path, result, {'experiment_id': 'pilot'})['G'] == .4
    altered = dict(result, G=.8)
    with pytest.raises(ValueError, match='disagree: G'):
        DRIVER._check_evidence_outcome(path, altered, {'experiment_id': 'pilot'})
