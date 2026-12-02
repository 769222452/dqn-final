"""Resume, corruption, and actual-input identity checks for plan experiments."""
import copy
import json
from pathlib import Path
import subprocess

import pytest

from target_rl import plan_identity as P


def manifest(**changes):
    value = {'schema': P.SCHEMA, 'plans': list(range(16)), 'configuration': {'tracking': 20}, **changes}
    return {**value, 'id': P.content_hash(value)}


def stored(tmp_path):
    s = P.PlanStore(tmp_path/'run', manifest())
    s.register_state(3, 300, P.snapshot_hash({'x': [40e3, 2300, -.01, 7e5], 'est': {'n': 10}}),
                     features=[1., 2., 3.])
    return s


def test_partial_state_does_not_complete_and_resume_keeps_other_plans(tmp_path):
    s = stored(tmp_path)
    for k in range(7):
        s.write_plan(3, 300, k, {'G_end': k/10})
    reopened = P.PlanStore(tmp_path/'run', manifest())
    assert reopened.missing_plans(3, 300) == list(range(7, 16))
    assert not reopened.state_status(3, 300)['accounted_complete']
    with pytest.raises(P.IncompleteLabels):
        reopened.rows()
    for k in reopened.missing_plans(3, 300):
        reopened.write_plan(3, 300, k, {'G_end': k/10})
    assert reopened.state_status(3, 300)['labels_complete']
    assert len(reopened.rows()) == 16
    assert not reopened.write_plan(3, 300, 2, {'G_end': .2})
    with pytest.raises(P.IdentityMismatch, match='overwrite'):
        reopened.write_plan(3, 300, 2, {'G_end': 99})


def test_explicit_failure_is_accounted_but_not_fabricated_label(tmp_path):
    s = stored(tmp_path)
    for k in range(15):
        s.write_plan(3, 300, k, {'G_end': -.2})
    s.write_plan(3, 300, 15, {'error': 'nonfinite solver state'}, status='numerical_failure')
    status = s.state_status(3, 300)
    assert status['accounted_complete'] and not status['labels_complete']
    assert status['status_counts']['numerical_failure'] == 1
    with pytest.raises(P.IncompleteLabels):
        s.rows()
    records = s.rows(require_complete=False)
    assert len(records) == 16
    assert 'G_end' not in records[-1]
    assert records[-1]['record_status'] == 'numerical_failure'


def test_unreachable_state_keeps_all_plan_statuses(tmp_path):
    s = stored(tmp_path)
    for k in range(16):
        s.write_plan(3, 300, k, {'reason': 'prefix certification refused', 'prefix_t': 168}, status='unreachable')
    assert s.state_status(3, 300)['status_counts']['unreachable'] == 16
    assert not s.state_status(3, 300)['labels_complete']
    assert all('G_end' not in r for r in s.rows(require_complete=False))


def test_changed_identity_never_reuses_or_overwrites_results(tmp_path):
    s = stored(tmp_path)
    s.write_result('deploy', {'case': 0, 'policy': 'ridge_G_s0'}, {'G': 1.2}, 'selector-A')
    with pytest.raises(P.IdentityMismatch):
        P.PlanStore(tmp_path/'run', manifest(configuration={'tracking': 30}))
    with pytest.raises(P.IdentityMismatch):
        s.read_result('deploy', {'case': 0, 'policy': 'ridge_G_s0'}, 'selector-B')
    assert s.read_result('deploy', {'case': 0, 'policy': 'ridge_G_s0'}, 'selector-A') == {'G': 1.2}
    assert s.read_result('deploy', {'case': 1, 'policy': 'ridge_G_s0'}, 'selector-A') is None


def test_state_and_label_tampering_are_detected(tmp_path):
    s = stored(tmp_path)
    s.write_plan(3, 300, 0, {'G_end': .3})
    p = s.state_dir(3, 300)/'plan_00.json'
    j = json.loads(p.read_text())
    j['row']['G_end'] = .9
    p.write_text(json.dumps(j))
    with pytest.raises(P.IdentityMismatch, match='verification'):
        s.missing_plans(3, 300)
    q = s.state_dir(3, 300)/'state.json'
    j = json.loads(q.read_text())
    j['features'][0] = 99
    q.write_text(json.dumps(j))
    with pytest.raises(P.IdentityMismatch, match='header'):
        s.read_state(3, 300)


def test_only_terminal_complete_writes_are_visible_and_unknown_output_is_refused(tmp_path):
    s = stored(tmp_path)
    (s.state_dir(3, 300)/'.plan_00.json.abandoned.tmp').write_text('{incomplete')
    assert s.missing_plans(3, 300) == list(range(16))
    with pytest.raises(ValueError, match='terminal'):
        s.write_plan(3, 300, 0, {}, status='interrupted')
    orphan = tmp_path/'orphan'
    orphan.mkdir()
    (orphan/'old.json').write_text('{}')
    with pytest.raises(P.IdentityMismatch, match='no experiment identity'):
        P.PlanStore(orphan, manifest())


def test_snapshot_covers_controller_estimator_and_transition():
    x = {'x': [40000., 2300., .01, 10000.], 'cl_t': .03,
         'est': {'num': [1., 2.], 'den': [1., 2.]},
         'transition': {'source': 1, 'target': 8, 'elapsed': 3}}
    hashes = {P.snapshot_hash(x)}
    for field, value in [('cl_t', .04), ('est', {'num': [2., 3.], 'den': [1., 2.]}),
                         ('transition', {'source': 1, 'target': 8, 'elapsed': 4})]:
        hashes.add(P.snapshot_hash({**x, field: value}))
    assert len(hashes) == 4
    assert P.snapshot_hash(b'exact checkpoint') != P.snapshot_hash(b'changed checkpoint')
    with pytest.raises(TypeError, match='Unsupported'):
        P.snapshot_hash(object())


def test_selector_weights_and_normalisation_are_bound():
    sel = {'kind': 'ridge', 'inputs': [0, 1], 'mu': [2., 3.], 'sd': [1., 1.],
           'coef': [[1., 2.], [3., 4.]], 'intercept': [0., 0.], 'margin': float('inf')}
    a = P.selector_identity(manifest(), sel)
    changed_mu = copy.deepcopy(sel)
    changed_mu['mu'][0] += 1
    changed_coef = copy.deepcopy(sel)
    changed_coef['coef'][0][0] += 1
    assert len({a, P.selector_identity(manifest(), changed_mu),
                P.selector_identity(manifest(), changed_coef)}) == 3


def _git(root, *args):
    r = subprocess.run(['git', '-c', f'safe.directory={root.as_posix()}', *args], cwd=root,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def _asset_repo(tmp_path):
    root = tmp_path/'repo'
    for directory in ('src/target_rl', 'configs', 'data/snapshot/aerodynamics', 'data/model'):
        (root/directory).mkdir(parents=True)
    (root/'src/target_rl/a.py').write_text('VALUE=1\n')
    (root/'configs/mission.yaml').write_text('model:\n  atmosphere: configs/environment.yaml\n')
    (root/'configs/environment.yaml').write_text('temperature: 240\n')
    (root/'configs/trajectory.yaml').write_text('steps: 120\n')
    (root/'data/grid.npz').write_bytes(b'predicted aero data')
    (root/'data/snapshot/aerodynamics/p2_grid.npz').write_bytes(b'certified aero data')
    (root/'data/snapshot/manifest.json').write_text(json.dumps({'geometry_count': 2091, 'files': []}))
    (root/'data/snapshot/generator_candidates.json').write_text(json.dumps({'geometry_ids': list(range(96))}))
    (root/'data/model/controller.npz').write_bytes(b'learned surrogate')
    (root/'data/model/controller.json').write_text('{"normalization": [1, 2]}')
    rt = {'physical': {'mission': 'configs/mission.yaml', 'trajectory': 'configs/trajectory.yaml',
                       'snapshot': 'data/snapshot'}, 'surrogate': 'data/model/controller.npz',
          'model_sha256': P.file_sha256(root/'data/model/controller.npz')}
    (root/'configs/runtime.json').write_text(json.dumps(rt))
    cfg = {'chain': {'runtime': 'configs/runtime.json'}, 'aero': {'active': 'F8D2000B', 'libraries': {
        'F8D2000B': {'path': 'data/grid.npz', 'sha256': P.file_sha256(root/'data/grid.npz')}}}}
    _git(root, 'init')
    _git(root, 'add', '.')
    _git(root, '-c', 'user.name=Plan identity test', '-c', 'user.email=test@example.invalid',
         'commit', '-m', 'fixture')
    return root, cfg


def test_actual_assets_cases_and_sources_affect_identity(tmp_path):
    root, cfg = _asset_repo(tmp_path)
    args = (cfg, list(range(16)), [{'scenario': {'seed': 1100}, 'target': {'D': 2000}}],
            [{'scenario': {'seed': 1400}, 'target': {'D': 2200}}])
    original = P.build_experiment_identity(*args, root=root, resources={'workers': 3})
    assert original['dependencies']['candidate_count'] == 96
    assert 'configs/environment.yaml' in original['dependencies']['files']
    changed_cases = P.build_experiment_identity(cfg, list(range(16)),
                                               [{'scenario': {'seed': 1101}, 'target': {'D': 2000}}],
                                               args[3], root=root, resources={'workers': 3})
    changed_resources = P.build_experiment_identity(*args, root=root, resources={'workers': 4})
    (root/'data/snapshot/generator_candidates.json').write_text(json.dumps({'geometry_ids': list(range(1, 97))}))
    changed_candidates = P.build_experiment_identity(*args, root=root, resources={'workers': 3})
    (root/'data/model/controller.json').write_text('{"normalization": [1, 3]}')
    changed_norm = P.build_experiment_identity(*args, root=root, resources={'workers': 3})
    assert len({x['id'] for x in (original, changed_cases, changed_resources, changed_candidates, changed_norm)}) == 5
    (root/'src/target_rl/a.py').write_text('VALUE=2\n')
    with pytest.raises(P.IdentityMismatch, match='Commit'):
        P.build_experiment_identity(*args, root=root)
    diagnostic = P.build_experiment_identity(*args, root=root, require_clean=False)
    assert not diagnostic['source']['source_clean']
    assert diagnostic['source']['sha256'] != original['source']['sha256']


def test_declared_hash_corruption_and_missing_inputs_stop_identity(tmp_path):
    root, cfg = _asset_repo(tmp_path)
    (root/'data/model/controller.npz').write_bytes(b'corrupt model')
    with pytest.raises(P.IdentityMismatch, match='Declared input'):
        P.dependency_manifest(cfg, root)
    (root/'configs/environment.yaml').unlink()
    with pytest.raises(FileNotFoundError, match='missing'):
        P.dependency_manifest(cfg, root)


def test_lookahead_qualification_manifest_is_a_live_dependency(tmp_path):
    root, cfg = _asset_repo(tmp_path)
    qualification = root/'data/qualification'
    qualification.mkdir()
    (qualification/'AB_metrics.json').write_text('{"passed": true}')
    manifest_file = qualification/'manifest.json'
    manifest_file.write_text('{"qualification": "original"}')
    runtime_file = root/'configs/runtime.json'
    runtime = json.loads(runtime_file.read_text())
    runtime['safety_options'] = {
        'lookahead_qualification_report': 'data/qualification/AB_metrics.json'}
    runtime_file.write_text(json.dumps(runtime))
    first = P.dependency_manifest(cfg, root)
    assert 'data/qualification/manifest.json' in first['files']
    manifest_file.write_text('{"qualification": "changed"}')
    second = P.dependency_manifest(cfg, root)
    assert first['sha256'] != second['sha256']
    manifest_file.unlink()
    with pytest.raises(FileNotFoundError, match='qualification manifest'):
        P.dependency_manifest(cfg, root)


def test_keys_and_paths_cannot_escape_store(tmp_path):
    s = stored(tmp_path)
    with pytest.raises(ValueError):
        s.write_plan(3, 300, 16, {})
    with pytest.raises(P.IdentityMismatch):
        s.write_plan(3, 300, 0, {'case': 9})
    with pytest.raises(ValueError):
        s.write_result('../outside', {}, {})
    with pytest.raises(ValueError):
        P.file_manifest(tmp_path/'run', ['../elsewhere'])
