"""A no-override suffix must reproduce recorded parent decisions exactly."""
from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path

from target_rl.plan_identity import content_hash, snapshot_hash


SCRIPT = (Path(__file__).resolve().parents[1]/'experiments/v4r/'
          'recovery_20261211/replay_equivalence.py')
SPEC = importlib.util.spec_from_file_location('v4r_replay_equivalence', SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _fixture(tmp_path, checkpoint=48):
    outcome = dict(G=1.0, hit=True, feasible=True, reason='END', t_end=144.0,
                   range_km=2100.0, V_end=1100.0, h_end=30000.0,
                   dD_km=0.0, dV_mps=0.0, failure_category='COMPLETED_HIT',
                   n_switches=0, min_margin=.1, violated_constraints=[])
    flight = dict(schema='plan-flight-state/1', attributes=dict(t=float(checkpoint), done=False),
                  scenario=dict(seed=8), target=dict(name='target'), field={},
                  estimator={}, chain_state={})
    state = dict(schema='v4r-recovery-branch/1', experiment_id='study',
                 policy_sha256='policy', flight=flight, controller=dict(u=[0.]*6),
                 snapshot_hash=snapshot_hash(flight))
    state['id'] = content_hash(state)
    parent = dict(case_id='case_F', experiment_id='study', parent=outcome,
                  snapshots={str(checkpoint): state})
    manifest = dict(schema='v4r-recovery-pilot/1',
                    parent_policy=dict(content_sha256='policy'),
                    selected=[dict(case=dict(case_id='case_F'))], times=[48, 96])
    manifest['id'] = content_hash(manifest)
    parent['experiment_id'] = manifest['id']
    state['experiment_id'] = manifest['id']
    state['id'] = content_hash({k: v for k, v in state.items() if k != 'id'})
    baseline = dict(experiment_id='study', state_id=state['id'],
                    policy_sha256='policy', snapshot_hash=state['snapshot_hash'],
                    candidate=None, result=outcome)
    baseline['experiment_id'] = manifest['id']
    baseline['id'] = content_hash(baseline)

    def decision(t):
        return dict(kind='decision', before=dict(t=float(t), x=[float(t)],
                                             chain_state=dict(t=t)),
                    t_end=float(t+48), x_end=[float(t+48)], status_reason=None,
                    execution=dict(chosen_action=2, pool_key='same',
                                   truth_rollout=dict(x=[float(t+48)])))

    header_parent = dict(kind='header', schema='plan-flight-evidence/1',
                         metadata=dict(experiment_id=manifest['id'], case_id='case_F',
                                       policy_sha256='policy', branch='parent'),
                         initial_state=dict(attributes=dict(t=0),
                                            scenario=flight['scenario'], target=flight['target']))
    header_baseline = dict(kind='header', schema='plan-flight-evidence/1',
                           metadata=dict(experiment_id=manifest['id'], parent_policy_sha256='policy',
                                         snapshot_hash=state['snapshot_hash'], branch='baseline'),
                           initial_state=dict(flight, evidence_stats={}, exception=None))
    parent_rows = [header_parent]+[decision(t) for t in (0, 48, 96)]+[dict(kind='outcome', **outcome)]
    baseline_rows = ([header_baseline]+[decision(t) for t in (48, 96) if t >= checkpoint]
                     +[dict(kind='outcome', **outcome)])
    paths = [tmp_path/name for name in ('manifest.json', 'parent.json', 'baseline.json',
                                       'parent_steps.jsonl.gz', 'baseline_steps.jsonl.gz')]
    paths[0].write_text(json.dumps(manifest), encoding='utf-8')
    paths[1].write_text(json.dumps(parent), encoding='utf-8')
    paths[2].write_text(json.dumps(baseline), encoding='utf-8')

    def save_gz(path, rows):
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row)+'\n')

    save_gz(paths[3], parent_rows)
    save_gz(paths[4], baseline_rows)
    return paths, parent_rows, baseline_rows, save_gz


def test_equal_suffix_has_complete_identity_and_zero_differences(tmp_path):
    paths, _, _, _ = _fixture(tmp_path)
    report = AUDIT.audit(*paths, time_s=48)
    assert report['status'] == 'VALID'
    assert report['parent_decisions'] == 3
    assert report['baseline_decisions'] == report['compared_suffix_decisions'] == 2
    assert report['terminal_equal'] is True
    assert report['first_difference'] is None
    assert report['evidence_stats_scope']['baseline'] == 'suffix only'
    assert all(len(item['sha256']) == 64 for item in report['files'].values())


def test_missing_and_duplicate_decision_are_detected(tmp_path):
    paths, _, baseline_rows, save_gz = _fixture(tmp_path)
    missing = [baseline_rows[0], baseline_rows[2], baseline_rows[3]]
    save_gz(paths[4], missing)
    report = AUDIT.audit(*paths, time_s=48)
    assert report['status'] == 'INVALID'
    assert any('first decision time' in error or 'decision-count' in error
               for error in report['errors'])
    duplicated = [baseline_rows[0], baseline_rows[1], deepcopy(baseline_rows[1]),
                  baseline_rows[2], baseline_rows[3]]
    save_gz(paths[4], duplicated)
    report = AUDIT.audit(*paths, time_s=48)
    assert report['status'] == 'INVALID'
    assert any('duplicate decision' in error for error in report['errors'])


def test_changed_action_state_and_terminal_are_reported(tmp_path):
    paths, _, baseline_rows, save_gz = _fixture(tmp_path)
    baseline_rows[1]['execution']['chosen_action'] = 3
    baseline_rows[2]['x_end'] = [99.]
    baseline_rows[-1]['G'] = 0.0
    save_gz(paths[4], baseline_rows)
    report = AUDIT.audit(*paths, time_s=48)
    assert report['status'] == 'INVALID'
    assert 'execution.chosen_action' in report['first_difference']['fields']
    assert any('baseline evidence outcome: G differs' in error for error in report['errors'])


def test_wrong_checkpoint_is_rejected(tmp_path):
    paths, _, _, _ = _fixture(tmp_path)
    report = AUDIT.audit(*paths, time_s=96)
    assert report['status'] == 'INVALID'
    assert any('Requested checkpoint' in error for error in report['errors'])


def test_later_legal_boundary_replays_only_its_suffix(tmp_path):
    paths, _, _, _ = _fixture(tmp_path, checkpoint=96)
    report = AUDIT.audit(*paths, time_s=96)
    assert report['status'] == 'VALID'
    assert report['parent_decisions'] == 3
    assert report['compared_suffix_decisions'] == 1


def test_tampered_manifest_identity_is_rejected(tmp_path):
    paths, _, _, _ = _fixture(tmp_path)
    manifest = json.loads(paths[0].read_text(encoding='utf-8'))
    manifest['times'] = [48]
    paths[0].write_text(json.dumps(manifest), encoding='utf-8')
    report = AUDIT.audit(*paths, time_s=48)
    assert report['status'] == 'INVALID'
    assert any('Pilot manifest content identity mismatch' in error for error in report['errors'])
