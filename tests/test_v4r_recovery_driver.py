"""Pilot selection and no-overwrite evidence contract."""
import importlib.util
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
