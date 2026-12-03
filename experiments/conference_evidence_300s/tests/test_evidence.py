"""SYNTHETIC_FIXTURE only; no scientific observations are generated here."""
import copy
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (COMMON, comparable, completion, geometry_check, loads,
                    paired_statistics, prefix, read_steps, validate_inventory, write_output)
from analyze_existing_results import formal_comparisons


def case(method='C_M', scenario='S0', seed=None):
    d = dict(method_id=method, group=method, scenario_id=scenario, training_seed=seed,
             ensemble_member_count=5 if seed is not None else None,
             protocol_id='SYNTHETIC_FIXTURE', original_task_duration_s=1200.,
             observation_window_end_s=300., analysis_kind='prefix_observation',
             observation_available=True, original_terminal_time_s=1200.,
             original_mission_completed=True, raw_stop_reason='SUCCESS',
             completion_category='COMPLETED_REPORTED', record_status='VERIFIED',
             observation_window_validity='VERIFIED', range_at_observation_km=2.,
             scenario_kind='synthetic', actual_geometry_record_validation={'fixed_audit_status': 'VERIFIED'})
    d.update({k: 'SYNTHETIC_'+k for k in COMMON if k not in d})
    return d


def expected(rows):
    return {'status': 'FROZEN', 'cases': [{k: r[k] for k in ('method_id', 'scenario_id', 'training_seed')} for r in rows]}


def steps(until=600):
    return [dict(t_start_s=float(t), t_end_s=float(t+3),
                 pre_context={'t': float(t), 'x': [40000., 2000., 0., t*2.], 'source': 0, 'target': 0, 'fraction': 1.},
                 range_m=(t+3)*2., transition_started=False,
                 quantities_start=[[10000., 100., 1.] for _ in range(6)]) for t in range(0, until, 3)]


def summary(t=600, stop='EXTERNAL_INTERRUPT', complete=False):
    return {'t_end_s': t, 'stop': stop, 'completed': complete}


def test_missing_formal_case_incomplete():
    a, b = case(), case(scenario='S1')
    report = validate_inventory([a], expected([a, b]))
    assert report['status'] == 'INCOMPLETE' and len(report['missing']) == 1


def test_duplicates_and_extra_detected():
    a = case()
    report = validate_inventory([a, a, case(scenario='extra')], expected([a]))
    assert report['status'] == 'INCOMPLETE'
    assert len(report['duplicates']) == len(report['extra']) == 1


def test_no_manifest_is_draft_not_directory_denominator():
    report = validate_inventory([case()])
    assert report['status'] == 'DRAFT' and report['expected_count'] is None


def test_empty_or_duplicate_frozen_manifest_invalid():
    assert validate_inventory([], expected([]))['status'] == 'INCOMPLETE'
    assert validate_inventory([case()], expected([case(), case()]))['invalid_expected_manifest']


def test_prefix_not_independent():
    row = case()
    row['analysis_kind'] = 'independent_task_results'
    assert validate_inventory([row], expected([row]))['status'] == 'INCOMPLETE'


def test_stop_before_window_never_imputed():
    p = prefix(steps(297), summary(297))
    assert not p['observation_available']
    assert p['range_at_observation_km'] is None
    assert p['reason'] == 'STOPPED_BEFORE_WINDOW'


def test_later_failure_retains_legal_prefix():
    p = prefix(steps(), summary())
    assert p['observation_available'] and p['observation_window_completed']
    assert p['range_at_observation_km'] == .6
    assert p['state_at_observation_h_V_gamma_s'][-1] == 600.
    assert p['original_mission_completed'] is False and p['raw_stop_reason'] == 'EXTERNAL_INTERRUPT'
    assert p['observation_window_validity'] == 'UNVERIFIED'


def test_end_range_is_not_previous_pre_state():
    p = prefix(steps(300), summary(300))
    assert p['range_at_observation_km'] == .6
    assert p['state_at_observation_h_V_gamma_s'] is None
    assert p['reason'] == 'END_RANGE_ONLY_NO_END_STATE'


def test_conflicting_time_and_boundary_range_rejected():
    records = steps()
    records[100]['pre_context']['t'] = 297.
    with pytest.raises(ValueError, match='CONFLICTING_PRE_STATE_TIME'):
        prefix(records, summary())
    records = steps()
    records[100]['pre_context']['x'][3] = 594.
    with pytest.raises(ValueError, match='CONFLICTING_BOUNDARY_RANGE'):
        prefix(records, summary())


def test_gapped_log_not_completed():
    records = steps()
    del records[20]
    with pytest.raises(ValueError, match='GAPPED'):
        prefix(records, summary())


def test_constant_CL_changing_geometry_not_fixed():
    records = steps(9)
    for r in records:
        r['CL_cmd'] = .025
    records[1]['pre_context']['target'] = 2
    assert geometry_check(records)['fixed_audit_status'] == 'BLOCKED'
    assert geometry_check(steps(9))['fixed_audit_status'] == 'UNVERIFIED'


def test_five_members_not_five_training_seeds():
    rows = [case('R_M', f'S{i}', 17) for i in range(5)]
    assert validate_inventory(rows, expected(rows))['training_seeds'] == [17]


def test_layered_comparability():
    a, b = case('C_F'), case('R_M', seed=17)
    a.update(policy_hash='A', experiment_identity='A', morph_mode='fixed')
    b.update(policy_hash='B', experiment_identity='B', morph_mode='morph')
    assert comparable(a, b) == []
    for key in ('physics_asset_hash', 'aerodynamic_database_hash', 'execution_contract_hash', 'data_use'):
        bad = dict(b, **{key: 'different'})
        assert 'MISMATCH:'+key in comparable(a, bad)
    assert 'UNKNOWN:physics_asset_hash' in comparable(a, dict(b, physics_asset_hash=None))


@pytest.mark.parametrize('field,value', [('data_use', 'other_split'), ('original_task_duration_s', 1500),
                                        ('physics_asset_hash', 'other_physics')])
def test_formal_mixed_conditions_detected(field, value):
    a, b = case(), case(scenario='S1')
    b[field] = value
    assert validate_inventory([a, b], expected([a, b]))['status'] == 'INCOMPLETE'


@pytest.mark.parametrize('stop,t', [('CONSTRAINT_VIOLATION', 1200), ('SUCCESS', 297), ('DONE', 500)])
def test_contradictory_completion_rejected(stop, t):
    with pytest.raises(ValueError, match='CONTRADICTORY_COMPLETION'):
        completion(summary(t, stop, True), 1200)


def test_refusal_not_physical_violation():
    assert completion(summary(10, 'NEXT_STATE_NOT_CERTIFIED'), 1200) == 'CERTIFICATION_REJECTION'
    assert completion(summary(10, 'EXECUTION_REFUSED:OCP'), 1200) == 'EXECUTION_REJECTION'
    assert completion(summary(10, 'AERO_DOMAIN_EXIT'), 1200) == 'AERO_DOMAIN_EXIT'
    assert completion({'stop': 'DONE'}, 1200) == 'UNVERIFIED_DONE'


@pytest.mark.parametrize('data', ['{"x":NaN}', '{"x":1e999}', '{"x":1,"x":2}'])
def test_nonfinite_duplicate_json_rejected(data):
    with pytest.raises(ValueError):
        loads(data)


def test_corrupt_gzip_and_unreadable_evidence_explicit(tmp_path):
    p = tmp_path/'SYNTHETIC_FIXTURE.gz'
    p.write_bytes(b'not gzip')
    with pytest.raises((OSError, EOFError)):
        read_steps(p)
    with pytest.raises(FileNotFoundError):
        read_steps(tmp_path/'missing.gz')


def test_truncated_gzip_not_partial_success(tmp_path):
    p = tmp_path/'SYNTHETIC_FIXTURE.gz'
    p.write_bytes(gzip.compress(b'{"a":1}\n')[:-5])
    with pytest.raises(EOFError):
        read_steps(p)


def test_engineering_failure_preserved_in_denominator():
    r = case()
    r.update(completion_category='ENGINEERING_ERROR', raw_stop_reason='ENGINEERING_ERROR',
             original_mission_completed=False, observation_available=False, original_terminal_time_s=2.)
    report = validate_inventory([r], expected([r]))
    assert report['expected_count'] == 1 and report['status'] == 'INCOMPLETE'


def test_reproducible_crossed_bootstrap_not_iid():
    data = [[1., 2., 4.], [-8., 3., 2.]]
    a = paired_statistics(data, samples=200)
    b = paired_statistics(data, samples=200)
    assert a == b and a['fit_seeds'] == 2 and a['shared_scenarios'] == 3
    assert a['mean'] == pytest.approx(np.mean(data))


def test_formal_comparison_requires_complete_identified_data():
    rows = [case(g, f'S{i}', 17 if g.startswith('R') else None)
            for g in ('C_F', 'C_M', 'R_F', 'R_M') for i in range(2)]
    for r in rows:
        if r['group'] == 'R_M':
            r['range_at_observation_km'] = 3.
    m = expected(rows)
    good = formal_comparisons(rows, m, validate_inventory(rows, m))
    assert good['comparisons']['R_M-C_M']['statistics']['confidence'] == .975
    assert good['comparisons']['R_M-C_M']['statistics']['mean'] == 1.
    assert good['comparisons']['interaction']['statistics']['mean'] == 1.
    bad = formal_comparisons(rows[:-1], m, validate_inventory(rows[:-1], m))
    assert bad['comparisons']['R_M-C_M']['status'] == 'BLOCKED'
    rows[-1]['physics_asset_hash'] = None
    bad = formal_comparisons(rows, m, validate_inventory(rows, m))
    assert bad['comparisons']['R_M-C_M']['status'] == 'BLOCKED'


def test_output_cannot_overwrite_source_or_escape(tmp_path):
    with pytest.raises(ValueError, match='Output must'):
        write_output(tmp_path, 'source.py', 'bad')


def test_imports_do_not_import_production_runtime():
    assert not any(k.startswith(('certified_flight', 'rollout_improvement', 'target_rl')) for k in sys.modules)


def test_bundled_schemas_and_protocol_are_readable():
    from common import HERE, read_json
    from verify_outputs import schema_check
    schema_check(read_json(HERE/'EXPECTED_CASES.json'), read_json(HERE/'schemas/protocol.schema.json'))
    schema = read_json(HERE/'schemas/case.schema.json')
    with pytest.raises(ValueError, match='missing required'):
        schema_check({'schema_version': 'conference-evidence/1'}, schema)


def test_nonfinite_output_row_rejected_by_schema():
    from verify_outputs import schema_check
    with pytest.raises(ValueError, match='NONFINITE'):
        schema_check(float('inf'), {'type': 'number'})
