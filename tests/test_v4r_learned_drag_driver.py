"""Driver helpers: model parsing, method comparisons, fit-seed overlap and summary schema."""
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


@pytest.fixture(scope='module')
def driver():
    spec = importlib.util.spec_from_file_location('v4r_learned_drag', ROOT/'scripts'/'v4r_learned_drag.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_certification_refusal_details_survive_collection_and_evaluation(driver, monkeypatch, tmp_path):
    from target_rl import config
    from target_rl.v4r import flights, policy_control

    details = dict(t=1113., h=20500., V=1100., gamma=-.02, cl_des=.05,
                   level=.4, source='shape_a', target='shape_b',
                   reasons={'TRUE_OCP_SOLVE_FAILED': 12, 'CORRECTION_NO_FEASIBLE_WITNESS': 7})
    outcome = dict(hit=False, G=-4., dD_km=-100., dV_mps=-70.,
                   failure_category='CERTIFICATION_REJECTED', not_certified=details)
    case = dict(case_id='ld_90000_M', scenario_id='ld_90000')
    monkeypatch.setattr(config, 'load', lambda: {})
    monkeypatch.setattr(driver, '_load_model', lambda *args: {})
    monkeypatch.setattr(policy_control, 'collect_flight',
                        lambda *args: dict(result=outcome, actor='planner',
                                           obs=np.zeros((1, 1)), plans=np.zeros((1, 1)), max_plan_gap=None))
    collected = driver._collect_job((case, str(tmp_path), 'model.json', .05, None,
                                     {'drag_model': {'file_sha256': 'unused'}}))
    assert collected['not_certified'] == details

    monkeypatch.setattr(flights, 'pc_flight',
                        lambda *args: dict(result=outcome, controller={'kind': 'test'}))
    evaluated = driver._eval_job((driver.BASELINE, case, None, None, .05))
    assert evaluated['not_certified'] == details


def test_parse_models_names_and_rejects_duplicates(driver, tmp_path):
    one = tmp_path/'a.json'
    two = tmp_path/'b.json'
    parsed = driver.parse_models([str(one), f'nn_pc={two}'])
    assert parsed[driver.DEFAULT_MODEL_METHOD] == str(one.resolve())
    assert parsed['nn_pc'] == str(two.resolve())
    with pytest.raises(SystemExit):
        driver.parse_models([str(one), f'{driver.DEFAULT_MODEL_METHOD}={two}'])
    with pytest.raises(SystemExit):
        driver.parse_models([f'{driver.BASELINE}={one}'])


def test_comparisons_pair_every_method_with_baseline_then_chained(driver):
    assert driver.comparisons(('strong_pc_morph', 'poly')) == [('poly', 'strong_pc_morph')]
    assert driver.comparisons(('strong_pc_morph', 'poly', 'nn')) == [
        ('poly', 'strong_pc_morph'), ('nn', 'strong_pc_morph'), ('nn', 'poly')]
    assert all(isinstance(p, tuple) for p in driver.comparisons(('a', 'b', 'c', 'd')))


def test_refuse_fit_overlap_uses_scenario_seeds(driver):
    model = {'fit_cases': ['ld_66000_F', 'ld_66000_M', 'ld_66001_F']}
    cases = [dict(scenario=dict(seed=66001))]
    with pytest.raises(SystemExit):
        driver._refuse_fit_overlap(cases, {'m': model})
    driver._refuse_fit_overlap([dict(scenario=dict(seed=66002))], {'m': model})


def _rows(methods, hits):
    rows = []
    for m in methods:
        for i, hit in enumerate(hits[m]):
            delta = 1. if hit else 6.
            rows.append(dict(method=m, case_id=f'ld_{8000+i//2}_{"FM"[i % 2]}', scenario_id=f'ld_{8000+i//2}',
                             stratum='FM'[i % 2], hit=bool(hit),
                             G=1. if hit else -.5 * math.log2(math.hypot(delta/5., 2./25.)), dD_km=delta, dV_mps=2.,
                             range_km=100.+delta, V_end=502., t_end=1200., h_end=100., min_margin=.1,
                             n_switches=1, reason='END', feasible=True, wall_s=.1,
                             failure_category='COMPLETED_HIT' if hit else 'COMPLETED_MISS', physical_violation=False,
                             total_failure=False, channels={}, controller={}, evidence_stats=dict(actual_truth_violation_steps=0,
                                 nominal_audit_rejections=0, oracle_attempts=0)))
    return rows


def test_summarize_reports_per_method_and_paired_lists(driver):
    methods = ('strong_pc_morph', 'poly', 'nn')
    hits = {'strong_pc_morph': [1, 0, 0, 1, 0, 0, 1, 0],
            'poly': [1, 1, 0, 1, 0, 1, 1, 0],
            'nn': [1, 1, 1, 1, 0, 1, 1, 1]}
    rows = _rows(methods, hits)
    cases = [dict(case_id=f'ld_{8000+i//2}_{"FM"[i % 2]}', scenario_id=f'ld_{8000+i//2}',
                  target=dict(name='example', range_km=100., speed_mps=500.)) for i in range(8)]
    out = driver.summarize(rows, methods, cases)
    assert out['cases'] == 8 and out['scenarios'] == 4
    assert out['methods']['strong_pc_morph']['hits'] == 3
    assert out['methods']['nn']['hit_rate'] == pytest.approx(7/8)
    assert out['methods']['poly']['by_stratum']['F'] == [2, 4]
    assert [p['comparison'] for p in out['paired']] == [
        'poly minus strong_pc_morph', 'nn minus strong_pc_morph', 'nn minus poly']
    chained = out['paired'][2]
    assert chained['rescued'] == ['ld_8001_F', 'ld_8003_M']
    assert chained['lost'] == []
    assert chained['mean_hit_difference'] == pytest.approx(.25)
    assert chained['table'] == dict(both_hit=5, left_only=2, right_only=0, neither=1)
    assert chained['clusters'] == 4
    assert out['methods']['poly']['strata']['F']['hits'] == 2


def test_summarize_requires_a_complete_denominator(driver):
    methods = ('strong_pc_morph', 'nn')
    rows = _rows(methods, {'strong_pc_morph': [1, 0], 'nn': [1]})
    cases = [dict(case_id=f'ld_8000_{s}', scenario_id='ld_8000',
                  target=dict(name='example', range_km=100., speed_mps=500.)) for s in 'FM']
    with pytest.raises(ValueError):
        driver.summarize(rows, methods, cases)
