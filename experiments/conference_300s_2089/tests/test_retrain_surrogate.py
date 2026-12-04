"""Split leakage, complete labels, frozen gates, identities and interrupted publication."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.conference_300s_2089 import surrogate_stage as stage


def small_spec():
    return dict(contexts=12, split_counts=dict(train=8, validation=2, test=2),
                scenario_split_counts=[4, 1, 1], seed=20261204, time_bins=2)


def context_rows():
    return [dict(id=f'{scenario}-seed{seed}-b{b}', flight=f'{scenario}-seed{seed}',
                 scenario_id=scenario, pre_context=dict(t=75 + 150*b, source=0, target=1))
            for scenario in ('s0', 's1', 's2', 's3', 's4', 's5')
            for seed in (17, 23, 41) for b in (0, 1)]


def test_context_selection_groups_all_seed_flights_by_scenario():
    rows, spec = context_rows(), small_spec()
    selected, splits = stage.select_contexts(rows, spec)
    assert (selected, splits) == stage.select_contexts(rows, spec)
    assert len({r['id'] for r in selected}) == spec['contexts']
    for split, count in spec['split_counts'].items():
        chosen = [r for r in selected if r['split'] == split]
        assert len(chosen) == count
        assert {r['scenario_id'] for r in chosen} <= {s for s, p in splits.items() if p == split}
        assert sum(r['pre_context']['t'] < 150 for r in chosen) == count // 2
    assert len(set(splits)) == 6


def test_short_split_never_borrows_from_other_scenarios():
    rows, spec = context_rows(), small_spec()
    split = stage.scenario_splits([r['scenario_id'] for r in rows], spec)
    rows = [r for r in rows if not (split[r['scenario_id']] == 'test' and r['pre_context']['t'] >= 150)]
    with pytest.raises(ValueError, match='Insufficient contexts in test time bin 1'):
        stage.select_contexts(rows, spec)


def make_source(tmp_path, wrong_hash=False):
    source = tmp_path / 'source'
    for r in context_rows():
        d = source / r['flight']
        d.mkdir(parents=True, exist_ok=True)
        stage.write_once(d/'identity.json', {
            'case': {'case_id': r['flight'], 'scenario_id': r['scenario_id']},
            'file_sha256': {stage.SNAPSHOT+'/manifest.json': 'wrong' if wrong_hash else stage.SNAPSHOT_SHA}})
        stage.write_once(d/'summary.json', {'stop': 'CERTIFICATION_REJECTED' if r['scenario_id']=='s0' else 'SUCCESS'})
        with (d/'steps.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'step': int(r['pre_context']['t']/150),
                                'pre_context': dict(r['pre_context'], control_contract='old')})+'\n')
    return source


def test_source_manifest_keeps_failed_flights_and_hashes(tmp_path):
    source = make_source(tmp_path)
    rows, manifest = stage.collect_contexts(source, tmp_path/'out', small_spec())
    assert len(manifest['source_inventory']) == 18
    assert len(manifest['source_failures']) == 3
    assert all(r['steps_sha256'] and r['summary_sha256'] for r in manifest['source_inventory'])
    assert all('control_contract' not in r['pre_context'] for r in rows)
    assert stage.collect_contexts(source, tmp_path/'out', small_spec()) == (rows, manifest)


def test_source_wrong_snapshot_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='not the frozen 2091 snapshot'):
        stage.collect_contexts(make_source(tmp_path, True), tmp_path/'out', small_spec())


def test_resume_retains_scientific_failure_and_rejects_identity_change(tmp_path, monkeypatch):
    row = context_rows()[0]
    identity = {'test': 'immutable'}
    result = dict(row, ok=False, reason='OCP_AUDIT_FAILED', context_sha256=stage.digest(row),
                  teacher_identity_sha256=stage.digest(identity))
    label = tmp_path/'labels'/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
    stage.write_once(label, result)
    monkeypatch.setattr(stage.mp, 'get_context', lambda *_: pytest.fail('A cached failed scientific label must not rerun'))
    assert stage.label_contexts([row], identity, tmp_path, 1) == [result]
    assert json.loads((tmp_path/'label_summary.json').read_text())['failure_counts'] == {'OCP_AUDIT_FAILED':1}
    with pytest.raises(ValueError, match='another experiment'):
        stage.label_contexts([dict(row, flight='changed')], identity, tmp_path, 1)


def test_worker_initialization_error_is_recorded_not_respawned(monkeypatch):
    def fail():
        raise RuntimeError('compiler unavailable')
    monkeypatch.setattr(stage, 'Teacher2091', fail)
    monkeypatch.setattr(stage, '_TEACHER', None)
    monkeypatch.setattr(stage, '_TEACHER_INIT_ERROR', None)
    monkeypatch.setattr(stage, '_TEACHER_ID', None)
    stage._init_teacher('frozen')
    result = stage._label(context_rows()[0])
    assert result['engineering_error'] and not result['ok']
    assert 'compiler unavailable' in result['traceback']


def test_teacher_has_2089_allowed_candidates_and_original_physics():
    teacher = stage.Teacher2091()
    assert len(teacher.db.ids) == 2091 and len(teacher.db.allowed_indices) == 2089
    assert {teacher.db.ids[i] for i in teacher.db.allowed_indices} == set(stage.allowed_ids())
    assert teacher.duration == 8.0 and teacher.mission.data['duration_s'] == 300
    assert teacher.physical['mission'] == 'configs/mission_300s.yaml'
    physical = stage.runtime_config(stage.ROOT)['physical']
    for key in ('transition', 'trajectory'):
        assert teacher.physical[key] == physical[key]
    assert teacher.physical['ocp'] == stage.objective_ocp(physical['ocp'], 'aligned')


def fake_metrics(accepted=100, dense_failures=0, mach_mae=.001):
    return {'teacher': {'wall_s': {'mean':10.}},
            'raw_network': {'planned_mach_error': {'mae':mach_mae},
                            'alpha_error_deg': {'rmse':.1, 'abs_p95':.2}},
            'corrected_network': {'accepted': accepted, 'independent_dense_failures':dense_failures,
                                  'wall_s':{'mean':1.}}}


@pytest.mark.parametrize('accepted,dense_failures,mach_mae,physical,overall',
                         [(100,0,.001,True,True), (89,0,.001,False,False),
                          (100,1,.001,False,False), (100,0,.02,True,False)])
def test_qualification_does_not_hide_accuracy_or_coverage_failure(
        tmp_path, monkeypatch, accepted, dense_failures, mach_mae, physical, overall):
    path = tmp_path/'controller.npz'
    path.write_bytes(b'test-model')
    path.with_suffix('.json').write_text('{}')
    gate = json.loads((stage.ROOT/'data/surrogate/controller.json').read_text())['gate_config']
    model = SimpleNamespace(metadata={'gate_config':gate, 'model_sha256':stage.sha256(path)})
    teacher = SimpleNamespace(plant=None, contract='test-contract')
    labels = [dict(split=split, ok=True) for split in ('validation','test') for _ in range(100)]
    monkeypatch.setattr(stage, 'PostCorrector', lambda *_: None)
    monkeypatch.setattr(stage, 'evaluate', lambda *_: fake_metrics(accepted,dense_failures,mach_mae))
    report = stage.qualify(teacher, model, path, labels, tmp_path/'qualification')
    assert report['P1_physical_gate_passed'] is physical
    assert report['qualification_passed'] is overall
    assert report['accuracy_gates_reported']['test_raw_planned_mach_mae']['threshold'] == .01
    monkeypatch.setattr(stage, 'evaluate', lambda *_: pytest.fail('Completed qualification must resume without reevaluation'))
    assert stage.qualify(teacher, model, path, labels, tmp_path/'qualification') == report
    path.with_suffix('.json').write_text('{"modified":true}')
    with pytest.raises(ValueError, match='differs'):
        stage.qualify(teacher, model, path, labels, tmp_path/'qualification')


def test_fresh_fit_recovers_interrupted_metadata_publication(tmp_path, monkeypatch):
    teacher = SimpleNamespace(db=SimpleNamespace(ids=list(range(2091))), physical={'trajectory':'x'},
                              mission=SimpleNamespace(config_path='m', path=lambda p:p))
    monkeypatch.setattr(stage, 'Teacher2091', lambda: teacher)
    labels = [dict(ok=True, split=split) for split, count in [('train',48),('validation',12),('test',24)] for _ in range(count)]
    stage.write_once(tmp_path/'labels.json', labels)
    identity = {'immutable':'teacher'}
    fitted = []
    def fresh_fit(*args):
        fitted.append(args)
        return {'new_weights':np.array([3.])}, {'dataset_sha256':stage.sha256(tmp_path/'labels.json')}
    monkeypatch.setattr(stage, 'fit', fresh_fit)
    monkeypatch.setattr(stage.SurrogateController, 'load', lambda *_: 'reloaded-new-model')
    assert stage.fit_model(labels, identity, tmp_path)[1] == 'reloaded-new-model'
    assert len(fitted) == 1 and fitted[0][1] is labels
    meta = json.loads((tmp_path/'controller.json').read_text())
    assert meta['fitted_fresh'] and meta['candidate_count'] == 2089
    assert meta['candidate_ids_sha256'] == stage.digest(stage.allowed_ids())
    # Simulate interruption after NPZ rename, before the final metadata publication.
    (tmp_path/'controller.json').rename(tmp_path/'retained_metadata.json')
    stage.fit_model(labels, identity, tmp_path)
    assert len(fitted) == 1
    assert json.loads((tmp_path/'controller.json').read_text()) == meta


def test_run_accepts_protocol_path_and_refuses_unreviewed_budget(tmp_path):
    protocol = tmp_path/'protocol.json'
    stage.write_once(protocol, {'surrogate':dict(stage.SPEC, contexts=1),
                               'mission_s':300, 'mission_config':'configs/mission_300s.yaml'})
    with pytest.raises(ValueError, match='frozen design'):
        stage.run(protocol, tmp_path, stage.ROOT/'runs/test-never-created', 1)
