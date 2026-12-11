"""Archive-only tests for requested/executed CL and geometry-transition audit."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/v4r/recovery_20261211'))

from p4_diagnostic import audit_archive, write_results


def make_archive(tmp_path, *, wrong_digest=False, missing_cl=False):
    case = 'ld_1_M'
    header = {'kind': 'header', 'metadata': {'case': case, 'policy_sha256': 'policy-1'}}
    before = {'t': 0.0, 'CL_target': 0.11, 'requested_w': 0.4,
              'chain_state': {'transition': {'duration': 8.0}}}
    info = {'channel': 'FAST_APPROXIMATE', 'CL_cmd': 0.1,
            'diagnostics': {} if missing_cl else {'CL_final': 0.08, 'CL_actual': 0.07},
            'post_correction': {'selected_source': 'NETWORK', 'status': 'NETWORK_PLAN_ALREADY_SAFE'},
            'generator': {'morph_level': 0.4}, 'source_geometry': 'A', 'target_geometry': 'B',
            'fraction_start': 0.0, 'fraction_end': 0.375,
            'transition_started': True, 'transition_locked': False}
    executed = {'kind': 'decision', 'before': before, 't_end': 3.0, 'status_reason': None,
                'execution': {'info': info},
                'certificates': [{'status': 'VERIFIED_PASS',
                                  'after': {'transition': {'duration': 8.0}}}]}
    refused = {'kind': 'decision',
               'before': {'t': 3.0, 'CL_target': 0.11, 'requested_w': 0.4,
                          'chain_state': {'transition': {'duration': 8.0}}},
               't_end': 3.0, 'status_reason': 'NOT_CERTIFIED',
               'execution': None, 'certificates': []}
    outcome = {'kind': 'outcome', 'reason': 'NOT_CERTIFIED', 't_end': 3.0,
               'G': -4.0, 'failure_category': 'CERTIFICATION_REJECTED'}
    blob = gzip.compress(b''.join(json.dumps(x).encode() + b'\n'
                                  for x in (header, executed, refused, outcome)))
    flight = {'case_id': case, 'reason': 'NOT_CERTIFIED', 't_end': 3.0, 'G': -4.0,
              'failure_category': 'CERTIFICATION_REJECTED',
              'controller': {'policy_sha256': 'policy-1'},
              'evidence_sha256': '0' * 64 if wrong_digest else hashlib.sha256(blob).hexdigest()}
    path = tmp_path / 'diagnostic_replay_original.zip'
    prefix = 'diagnostic/replay/'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr(prefix + 'opened.json', json.dumps({
            'evidence': True, 'source': {'commit': 'frozen'},
            'models': {'mbrl_policy': {'sha256': 'policy-1'}}}))
        z.writestr(prefix + 'validation.json', json.dumps({'status': 'INVALID'}))
        z.writestr(prefix + 'flights.jsonl', json.dumps(flight) + '\n')
        z.writestr(prefix + 'evidence/mbrl_policy/' + case + '.jsonl.gz', blob)
    return path


def test_keeps_failed_step_and_marks_unlogged_w_missing(tmp_path):
    report, rows = audit_archive(make_archive(tmp_path))
    assert report['source_commit'] == 'frozen'
    assert report['original_replay_validation_status'] == 'INVALID'
    assert report['original_validation_known_endpoint_index_bug'] is False
    assert report['posthoc_fixed_full_audit'] == 'NOT_RUN'
    assert report['failure_categories'] == {'CERTIFICATION_REJECTED': 1}
    assert (report['decisions'], report['executed_decisions'], report['unexecuted_decisions']) == (2, 1, 1)
    executed, refused = rows
    assert (executed['CL_command'], executed['CL_nominal_3s_mean'],
            executed['CL_truth_3s_mean']) == (0.1, 0.08, 0.07)
    assert executed['quantized_w_action'] == executed['selected_w_level'] == 0.4
    assert executed['continuous_plan_w'] is None and executed['actual_w_numeric'] is None
    assert (executed['transition_fraction_start'], executed['transition_fraction_end'],
            executed['transition_duration_s']) == (0.0, 0.375, 8.0)
    assert refused['step_status'] == 'UNEXECUTED' and refused['CL_truth_3s_mean'] is None
    by = report['by_source_and_time']
    assert by[0]['mean_abs_command_minus_nominal_CL'] == pytest.approx(0.02)
    assert by[0]['mean_abs_nominal_minus_truth_CL'] == pytest.approx(0.01)
    assert by[0]['transition_started'] == by[0]['geometry_interpolating_within_step'] == 1
    assert by[1]['unexecuted'] == 1 and by[1]['CL_complete_triplets'] == 0
    write_results(report, rows, tmp_path / 'result')
    write_results(report, rows, tmp_path / 'result')


def test_missing_nominal_truth_is_reported_not_imputed(tmp_path):
    report, rows = audit_archive(make_archive(tmp_path, missing_cl=True))
    assert rows[0]['CL_nominal_3s_mean'] is rows[0]['CL_truth_3s_mean'] is None
    group = report['by_source_and_time'][0]
    assert group['CL_complete_triplets'] == 0
    assert group['mean_abs_command_minus_nominal_CL'] is None
    assert group['missing_by_field']['CL_truth_3s_mean'] == 1


def test_rejects_tampered_evidence(tmp_path):
    with pytest.raises(ValueError, match='digest mismatch'):
        audit_archive(make_archive(tmp_path, wrong_digest=True))


def test_archived_invalid_is_fixed_validator_bug_not_failed_timeline():
    archive = Path('D:/work/v4r-dagger-results-20261211/evidence/v4r_dagger/20261211/'
                   'archives/diagnostic_replay_original.zip')
    fixed = Path('D:/work/v4r-cert-evidence-20261211')
    if not archive.is_file() or not fixed.is_dir():
        pytest.skip('Local archived replay and reviewed validator checkout unavailable')
    report, rows = audit_archive(archive, fixed)
    assert report['original_replay_validation_status'] == 'INVALID'
    assert report['original_validation_known_endpoint_index_bug'] is True
    assert report['posthoc_fixed_validator_commit'] == 'd7adef37c609006083f0b27b6952afd2270a3508'
    fixed_result = report['posthoc_fixed_full_audit']
    assert fixed_result['status'] == 'VALID'
    assert fixed_result['decision_timelines_verified'] == fixed_result['expected'] == 4
    assert fixed_result['controller_identity'] == 'VERIFIED'
    assert len(rows) == 1486
