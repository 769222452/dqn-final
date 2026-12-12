"""Fabricated records only. No experiment, optimizer or training is invoked."""
import gzip
import json

import numpy as np
import pytest

from target_rl.plan_identity import content_hash, file_sha256
from target_rl.v4r.paired_evidence import audit_rows, strict_json
from target_rl.v4r.paired_identity import check_label_identity, check_policy_contract, verify_selection


def sample():
    cases = [dict(case_id='case_'+s, scenario_id='x', target=dict(name=s, range_km=100., speed_mps=1250.))
             for s in 'FM']
    rows = [dict(method='pc', case_id=c['case_id'], scenario_id='x', stratum=c['target']['name'],
                 G=1., hit=True, feasible=True, reason='END', t_end=1200., range_km=100.,
                 V_end=1250., h_end=20000., dD_km=0., dV_mps=0., n_switches=0, min_margin=.2, channels={},
                 wall_s=20., controller=dict(kind='legacy_pc'), failure_category='COMPLETED_HIT',
                 physical_violation=False, total_failure=False, evidence_stats=dict(actual_truth_violation_steps=0,
                     nominal_audit_rejections=0, oracle_attempts=0)) for c in cases]
    return rows, cases


@pytest.mark.parametrize('change', [dict(method='other'), dict(case_id='extra'), dict(scenario_id='other'),
                         dict(stratum='M'), dict(dD_km=float('nan')), dict(G=float('inf')), dict(reason='END', t_end=90.),
                         dict(failure_category='ENGINEERING_EXCEPTION'), dict(hit=1), dict(feasible=False),
                         dict(total_failure=True), dict(physical_violation=True), dict(target='wrong'),
                         dict(range_km=150.), dict(exception={'type':'ValueError', 'message':'test'})])
def test_reject_bad_row(change):
    rows, cases = sample()
    rows[0].update(change)
    audit = audit_rows(rows, ['pc'], cases)
    assert audit['status'] == 'INVALID'
    assert audit['errors'][0].startswith('line 1:')


def test_duplicate_and_missing():
    rows, cases = sample()
    audit = audit_rows([rows[0], rows[0]], ['pc'], cases)
    assert 'line 2' in audit['errors'][0] and 'line 1' in audit['errors'][0]
    assert 'case_M' in audit['errors'][1]
    with pytest.raises(ValueError, match='one F and one M'):
        audit_rows(rows, ['pc'], cases[:1])


def test_real_scientific_failure_in_denominator():
    rows, cases = sample()
    rows[0].update(hit=False, G=-4., reason='NOT_CERTIFIED', t_end=33., feasible=False,
                   failure_category='CERTIFICATION_REJECTED', total_failure=True)
    audit = audit_rows(rows, ['pc'], cases)
    assert audit['status'] == 'VALID' and audit['expected'] == 2
    assert audit['evidence_files'] == 'NOT_VERIFIED'
    assert audit['missing_flat_fields']['exception'] == 2


@pytest.mark.parametrize('change', [
    {'min_margin': .3},
    {'evidence_stats': dict(committed_steps=1, attempted_steps=1, minimum_margins={'q': .2},
                            actual_truth_violation_steps=1, nominal_audit_rejections=0, oracle_attempts=0)},
    {'evidence_stats': dict(committed_steps=1, attempted_steps=1, minimum_margins={'q': -.1},
                            actual_truth_violation_steps=0, nominal_audit_rejections=0, oracle_attempts=0)},
])
def test_executed_constraint_evidence_must_agree(change):
    from certified_flight.diagnostics import MARGIN_NAMES
    rows, cases = sample()
    for row in rows:
        row['evidence_stats'].update(committed_steps=400, attempted_steps=400,
                                     minimum_margins=dict.fromkeys(MARGIN_NAMES, .2))
    assert audit_rows(rows, ['pc'], cases)['status'] == 'VALID'
    rows[0].update(change)
    assert audit_rows(rows, ['pc'], cases)['status'] == 'INVALID'


def test_terminal_errors_separate_completion_and_pair_on_same_cases():
    from copy import deepcopy
    from target_rl.v4r.paired_evidence import paired_completed_errors, terminal_errors
    rows, _ = sample()
    pc, policy = [deepcopy(rows[0]), deepcopy(rows[1])], [deepcopy(rows[0]), deepcopy(rows[1])]
    pc[0].update(hit=False, G=-4., reason='NOT_CERTIFIED', t_end=33., feasible=False,
                 failure_category='CERTIFICATION_REJECTED', total_failure=True, dD_km=20.)
    policy[0]['dD_km'] = 2.
    pc[1]['dD_km'] = 4.
    policy[1]['dD_km'] = 1.
    own = terminal_errors(pc)
    assert own['all_recorded_end_states']['cases'] == 2
    assert own['all_recorded_end_states']['mean_abs_dD_km'] == 12.
    assert own['completed_at_mission_time']['cases'] == 1
    paired = paired_completed_errors({r['case_id']: r for r in pc}, {r['case_id']: r for r in policy})
    assert paired['cases'] == 1 and paired['left_minus_right_abs_dD_km'] == 3.


@pytest.mark.parametrize('dr,dv,hit,expected', [(5.,25.,True,1.), (10.,0.,False,-.5),
                                                  (6.,40.,False,-.5), (1000.,0.,False,-3.)])
def test_terminal_reward_including_tolerance_and_cap(dr, dv, hit, expected):
    rows, cases = sample()
    row = rows[0]
    row.update(range_km=100.+dr, V_end=1250.+dv, dD_km=dr, dV_mps=dv, hit=hit, G=expected,
               failure_category='COMPLETED_HIT' if hit else 'COMPLETED_MISS')
    assert audit_rows(rows, ['pc'], cases)['errors'] == []
    row['G'] = expected-.01 if hit else expected+.01
    errors = audit_rows(rows, ['pc'], cases)['errors']
    assert len(errors) == 1 and 'line 1: G disagrees' in errors[0]


@pytest.mark.parametrize('text', ['{"x":NaN}', '{"x":Infinity}', '{"x":1e999}', '{"x":0,"x":1}'])
def test_strict_json(text):
    with pytest.raises(ValueError):
        strict_json(text)


def test_checks_evidence_header_digest_and_terminal(tmp_path):
    rows, cases = sample()
    folder = tmp_path/'pc'
    folder.mkdir()
    for row, case in zip(rows, cases):
        path = folder/(row['case_id']+'.jsonl.gz')
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(kind='header', schema='plan-flight-evidence/1',
                                         metadata=dict(method='strong_pc_morph', case=row['case_id'])))+'\n')
            stream.write(json.dumps(dict(row, kind='outcome', exception=None, target=case['target']['name']))+'\n')
        row['evidence_sha256'] = file_sha256(path)
    assert audit_rows(rows, ['pc'], cases, evidence=tmp_path)['status'] == 'VALID'
    rows[1]['n_switches'] = 1
    assert 'n_switches' in audit_rows(rows, ['pc'], cases, evidence=tmp_path)['errors'][0]
    rows[0]['evidence_sha256'] = '0'*64
    assert 'digest' in audit_rows(rows, ['pc'], cases, evidence=tmp_path)['errors'][0]


def test_model_and_margin_bound_separately_per_method():
    planner = dict(drag_model_sha256='teacher', certifier_q_margin=.05)
    model = dict(sha256='teacher')
    check_label_identity(planner, model, .05)
    for wrong_model, margin in [(model, None), (dict(sha256='other'), .05)]:
        with pytest.raises(ValueError):
            check_label_identity(planner, wrong_model, margin)
    rows, cases = sample()
    rows += [dict(r, method='student', controller=dict(kind='mbrl_policy', policy_sha256='a',
                                                       certifier_q_margin=.05)) for r in rows]
    contracts = dict(pc=dict(kind='legacy_pc'), student=rows[-1]['controller'].copy())
    assert audit_rows(rows, list(contracts), cases, contracts)['status'] == 'VALID'
    rows[-1]['controller']['policy_sha256'] = 'b'
    assert audit_rows(rows, list(contracts), cases, contracts)['status'] == 'INVALID'


def test_selected_bytes_and_content_must_match_dev(tmp_path):
    path = tmp_path/'p.json'
    model = dict(schema='sample', value=[1])
    model['sha256'] = content_hash(model)
    path.write_text(json.dumps(model), encoding='utf-8')
    dev = dict(opened=dict(models=dict(student=dict(schema='sample', sha256=model['sha256'],
                                                    file_sha256=file_sha256(path)))))
    verify_selection(dev, dict(student=path))
    path.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='differs'):
        verify_selection(dev, dict(student=path))


def test_feature_and_weight_layout():
    hidden = 2
    head = [np.zeros(shape).tolist() for shape in [(30, hidden), (hidden,), (hidden, hidden),
                                                    (hidden,), (hidden, 6), (6,)]]
    p = dict(hidden=hidden, plan_head=head, correction_head=head, obs_mean=[0.]*30, obs_std=[1.]*30,
             bounds=[[.3]*3+[0.]*3, [.95]*3+[1.]*3], delta=[.08,.08,.3,.1,.25,.3],
             phases=[400., 800.], cycle_s=48.)
    cfg = dict(predictor_corrector=dict(r_bounds=[.3, .95]))
    check_policy_contract(p, cfg)
    for key, value in [('obs_std', [1.]*29), ('plan_head', head[:-1]), ('cycle_s', 12.)]:
        with pytest.raises(ValueError):
            check_policy_contract(dict(p, **{key: value}), cfg)


@pytest.mark.parametrize('changes', [
    {'hit': False}, {'hit': 'True'}, {'total_failure': True}, {'total_failure': 0},
    {'feasible': 'False'}, {'failed': True}, {'physical_violation': True},
    {'min_margin': -.2}, {'min_margin': float('nan')}, {'G': -4.}, {'dD_km': 500.}, {'target_range_km': 10.},
    {'reason': 'NOT_CERTIFIED'}, {'exception': {}}, {'G_end': 2.},
])
def test_generic_outcomes_reject_contradictory_terminal(changes):
    from target_rl import config
    from target_rl.v4r.validation import InvalidScientificOutcome, validate_outcome
    rows, _ = sample()
    cfg = config.load(config.ROOT/'configs/v4r_decision_restart_s23.yaml')
    with pytest.raises(InvalidScientificOutcome):
        validate_outcome(dict(rows[0], **changes), cfg=cfg)


def test_every_payload_terminal_is_required_and_checked():
    from target_rl import config
    from target_rl.v4r.validation import InvalidScientificOutcome, validate_payload
    rows, _ = sample()
    cfg = config.load(config.ROOT/'configs/v4r_decision_restart_s23.yaml')
    for malformed in [dict(baseline=rows[0]), dict(candidate=rows[0]),
                      dict(baseline=rows[0], candidate={'G': float('nan')}),
                      dict(baseline=rows[0], candidate=rows[1], advantage=1.),
                      dict(result=rows[0], outcome=rows[1])]:
        with pytest.raises(InvalidScientificOutcome):
            validate_payload(malformed, cfg=cfg)


def test_manifest_requires_equal_scenario_parameters():
    from target_rl.v4r.paired_evidence import validate_manifest
    _, cases = sample()
    for case in cases:
        case.update(scenario_id='L2_7', scenario=dict(level='L2', seed=7, k_drag=1.))
    validate_manifest(cases, ['pc'])
    cases[1]['scenario']['k_drag'] = 1.5
    with pytest.raises(ValueError, match='scenario parameters'):
        validate_manifest(cases, ['pc'])
    del cases[1]['scenario']
    with pytest.raises(ValueError, match='scenario parameters'):
        validate_manifest(cases, ['pc'])


def test_invalid_or_empty_cached_validation_cannot_be_promoted():
    from target_rl.v4r.paired_evidence import require_valid
    ok = dict(status='VALID', errors=[], expected=2)
    require_valid(ok, expected=2)
    for item in [{}, {'errors': []}, dict(ok, status='INVALID'), dict(ok, expected=0),
                 dict(ok, expected=1), dict(ok, errors=['conflict']), dict(ok, expected=True)]:
        with pytest.raises(ValueError):
            require_valid(item, expected=2)


def test_empty_timeline_disguised_as_success_is_rejected(tmp_path):
    from target_rl.v4r.paired_evidence import check_evidence
    rows, cases = sample()
    row, case = rows[0], cases[0]
    row['evidence_stats'].update(committed_steps=0, attempted_steps=0, minimum_margins={})
    assert audit_rows(rows, ['pc'], cases)['status'] == 'INVALID'
    folder = tmp_path/'pc'
    folder.mkdir()
    path = folder/(row['case_id']+'.jsonl.gz')
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        print(json.dumps(dict(kind='header', schema='plan-flight-evidence/1',
                              initial_state={'attributes': {'t': 1200., 's0': 0.,
                                                            'x': [20000., 1250., 0., 100000.]}},
                              metadata=dict(method='strong_pc_morph', case=row['case_id']))), file=stream)
        print(json.dumps(dict(row, kind='outcome', exception=None, target=case['target']['name'])), file=stream)
    row['evidence_sha256'] = file_sha256(path)
    with pytest.raises(ValueError, match='counts'):
        check_evidence(tmp_path, row, case)
    with pytest.raises(ValueError, match='counts'):
        check_evidence(tmp_path, row, case, expected_start_s=1200.)
