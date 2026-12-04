"""Fresh full-library true-OCP distillation for the independent 300 s task.

Only states from the previous 2091-library development flights are reused. Every
teacher target and both fitted heads are generated afresh. Splits are by complete
initial-condition scenario, including all policy seeds and fixed/morphing arms.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
for _thread_key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_key] = '1'

import numpy as np
import yaml

from certified_flight.aero import AeroDatabase
from certified_flight.build import runtime_config
from certified_flight.corrector import PostCorrector
from certified_flight.distill import Teacher, fit
from certified_flight.lookahead import QUALIFIED_KEYS
from certified_flight.mission import Mission
from certified_flight.objectives import contract, objective_ocp, objective_safety
from certified_flight.ocp import TwoStageOCP
from certified_flight.plant import CompiledPlant
from certified_flight.serialization import clean
from certified_flight.surrogate import SurrogateController
from aoa_qualify_surrogate import evaluate
from experiments.conference_300s_delta2089.common import START, EXCLUDED, allowed_ids
from certified_flight.surrogate import Features

SNAPSHOT = 'data/geometry_f8d2000b'
MISSION_S = 300.
SNAPSHOT_SHA = 'e528f7ac6878a7c76b2dfd10b0b8597a499342d209009eaded7e9b967370e9aa'
SPEC = {'contexts': 1500, 'split_counts': {'train': 1050, 'validation': 225, 'test': 225},
        'scenario_split_counts': [15, 3, 3], 'seed': 20261204, 'time_bins': 20}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_once(path, value):
    path = Path(path)
    value = clean(value)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError('Existing artifact identity/content differs: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    with temporary.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def physical_config(root=ROOT):
    physical = deepcopy(runtime_config(root)['physical'])
    physical['snapshot'] = SNAPSHOT
    physical['mission'] = 'configs/mission_300s.yaml'
    physical['start_geometry'] = START
    physical['ocp'] = objective_ocp(physical['ocp'], 'aligned')
    physical['allowed_geometry_ids'] = allowed_ids()
    physical.pop('primary_controller', None)
    return physical


class Teacher2091(Teacher):
    """Original indexed 2091 table with the frozen 2089-candidate allowlist."""
    def __init__(self, root=ROOT):
        self.physical = physical_config(root)
        self.mission = Mission(root, self.physical['mission'])
        self.db = AeroDatabase(Path(root) / SNAPSHOT, allowed_ids=allowed_ids())
        if len(self.db.ids) != 2091 or sha256(self.db.directory / 'manifest.json') != SNAPSHOT_SHA:
            raise ValueError('Unexpected aerodynamic snapshot')
        self.plant = CompiledPlant(self.mission, self.db)
        trajectory = yaml.safe_load(self.mission.path(self.physical['trajectory']).read_text(encoding='utf-8'))
        self.ocp = TwoStageOCP(self.mission, self.db, trajectory, self.physical['ocp'], self.plant)
        self.contract = contract(self.physical)
        self.duration = float(self.physical['transition']['duration_s'])


def scenario_splits(scenarios, spec):
    names = sorted(set(scenarios))
    sizes = spec['scenario_split_counts']
    if len(names) != sum(sizes) or len(sizes) != 3:
        raise ValueError('Source scenario inventory differs from frozen protocol')
    order = np.random.default_rng(spec['seed']).permutation(names).tolist()
    out, cursor = {}, 0
    for split, count in zip(('train', 'validation', 'test'), sizes):
        for name in order[cursor:cursor + count]:
            out[name] = split
        cursor += count
    return out


def select_contexts(rows, spec):
    """Fixed scenario split and even 15 s bins; never borrow from another split."""
    if any(not 0 <= r['pre_context']['t'] < MISSION_S for r in rows):
        raise ValueError('Context outside the independent 300 s task')
    splits = scenario_splits([r['scenario_id'] for r in rows], spec)
    rng = np.random.default_rng(spec['seed'])
    selected = []
    bins = spec['time_bins']
    for split, total in spec['split_counts'].items():
        for b in range(bins):
            pool = [r for r in rows if splits[r['scenario_id']] == split and
                    min(int(r['pre_context']['t'] / (MISSION_S / bins)), bins - 1) == b]
            need = total // bins + (b < total % bins)
            if len(pool) < need:
                raise ValueError('Insufficient contexts in %s time bin %d' % (split, b))
            for index in rng.choice(len(pool), need, replace=False):
                selected.append(dict(pool[int(index)], split=split))
    if len(selected) != spec['contexts'] or len({r['id'] for r in selected}) != len(selected):
        raise ValueError('Context count/uniqueness differs')
    return sorted(selected, key=lambda r: r['id']), splits


def collect_contexts(source_results, out, spec):
    source_results, out = Path(source_results), Path(out)
    rows, inventory = [], []
    db = AeroDatabase(ROOT/SNAPSHOT, allowed_ids=allowed_ids())
    feature_map = Features(db, Mission(ROOT, 'configs/mission_300s.yaml'))
    for identity_path in sorted(source_results.glob('*/identity.json')):
        case_dir = identity_path.parent
        identity = json.loads(identity_path.read_text(encoding='utf-8'))
        if identity['file_sha256'].get(SNAPSHOT + '/manifest.json') != SNAPSHOT_SHA:
            raise ValueError('Source case is not the frozen 2091 snapshot: ' + case_dir.name)
        case = identity['case']
        log = case_dir / 'steps.jsonl'
        summary_path = case_dir / 'summary.json'
        summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
        item = {'case_id': case['case_id'], 'scenario_id': case['scenario_id'],
                'identity_sha256': sha256(identity_path), 'stop': summary.get('stop', 'MISSING'),
                'summary_sha256': sha256(summary_path) if summary_path.exists() else None,
                'steps_sha256': sha256(log) if log.exists() else None, 'recorded_steps': 0,
                'outside_new_task_steps': 0}
        if log.exists():
            with log.open(encoding='utf-8') as f:
                for line in f:
                    record = json.loads(line)
                    context = dict(record['pre_context'])
                    context.pop('control_contract', None)
                    if not 0 <= context['t'] < 1200:
                        raise ValueError('Invalid source context time')
                    if context['t'] >= MISSION_S:
                        item['outside_new_task_steps'] += 1
                        continue
                    if any(not 0 <= int(context[k]) < 2091 for k in ('source', 'target')):
                        raise ValueError('Source geometry index outside 2091 snapshot')
                    original_context = deepcopy(context)
                    replaced = []
                    for field in ('source', 'target'):
                        if db.ids[int(context[field])] in EXCLUDED:
                            replacement = db.generate(feature_map.mach(context), context['CL_des'])
                            if replacement['geometry_index'] is None:
                                raise ValueError('No retained equal-CL geometry for teacher context')
                            context[field] = replacement['geometry_index']
                            replaced.append(field)
                    if context['source'] == context['target']:
                        context['fraction'], context['rate'] = 1., 0.
                    rows.append({'id': case['case_id'] + '#%03d' % record['step'],
                                 'flight': case['case_id'], 'scenario_id': case['scenario_id'],
                                 'source': 'previous_2091_development_states_new_teacher_targets',
                                 'original_pre_context': original_context, 'geometry_reassigned_fields': replaced,
                                 'context_role': 'synthetic geometry reassignment of recorded physical state; new true-OCP targets',
                                 'pre_context': context})
                    item['recorded_steps'] += 1
        inventory.append(item)
    if not inventory:
        raise ValueError('No source flight identities')
    selected, splits = select_contexts(rows, spec)
    manifest = {'schema': 'conference-2091-contexts/1', 'spec': spec, 'source_inventory': inventory,
                'scenario_splits': splits, 'all_source_contexts': len(rows), 'selected': len(selected),
                'source_failures': [r for r in inventory if r['stop'] != 'SUCCESS'],
                'contexts_sha256': digest(selected), 'snapshot_sha256': SNAPSHOT_SHA}
    write_once(out / 'contexts_manifest.json', manifest)
    write_once(out / 'contexts.json', selected)
    return selected, manifest


def teacher_identity(protocol, contexts_manifest, root=ROOT):
    from experiments.conference_300s_delta2089.common import source_revision
    root = Path(root)
    paths = ['experiments/conference_300s_delta2089/allowed_geometry_ids.json', SNAPSHOT + '/manifest.json', SNAPSHOT + '/aerodynamics/p2_grid.npz',
             'experiments/conference_300s_delta2089/surrogate_stage.py',
             'experiments/conference_300s_delta2089/common.py',
             'scripts/aoa_qualify_surrogate.py', 'data/surrogate/controller.json', 'requirements.txt']
    for directory in ('src', 'configs'):
        paths += [p.relative_to(root).as_posix() for p in (root / directory).rglob('*')
                  if p.is_file() and p.suffix in ('.py', '.json', '.yaml', '.yml')]
    mission = Mission(root, physical_config(root)['mission'])
    paths.append(mission.data['initial_state']['source'])
    return {'schema': 'conference-2091-teacher/1', 'protocol_sha256': digest(protocol),
            'source_commit': source_revision(),
            'python': sys.version,
            'dependencies': {name: version(name) for name in ('numpy', 'scipy', 'casadi', 'PyYAML')},
            'contexts_manifest_sha256': digest(contexts_manifest), 'physical': physical_config(root),
            'candidate_count': 2089, 'candidate_rule': 'all_retained_2089_exclude_01351_00081',
            'source_sha256': {p: sha256(Path(root) / p) for p in paths}}


_TEACHER = None
_TEACHER_ID = None
_TEACHER_INIT_ERROR = None


def _init_teacher(identity_hash):
    global _TEACHER, _TEACHER_ID, _TEACHER_INIT_ERROR
    _TEACHER_ID = identity_hash
    try:
        _TEACHER = Teacher2091()
    except Exception:
        # Pool initializers otherwise respawn indefinitely on dependency/compiler failures.
        _TEACHER_INIT_ERROR = traceback.format_exc()


def _label(row):
    try:
        if _TEACHER_INIT_ERROR is not None:
            raise RuntimeError(_TEACHER_INIT_ERROR)
        result = _TEACHER.label(row['pre_context'])
    except Exception as exc:
        result = {'ok': False, 'reason': 'ENGINEERING_ERROR', 'engineering_error': True,
                  'error_type': type(exc).__name__, 'traceback': traceback.format_exc()}
    return dict(row, **result, context_sha256=digest(row), teacher_identity_sha256=_TEACHER_ID)


def label_contexts(rows, identity, out, workers):
    out = Path(out)
    identity_hash = digest(identity)
    write_once(out / 'teacher_identity.json', identity)
    directory = out / 'labels'
    directory.mkdir(parents=True, exist_ok=True)
    todo = []
    for row in rows:
        path = directory / (hashlib.sha256(row['id'].encode()).hexdigest() + '.json')
        if path.exists():
            prior = json.loads(path.read_text(encoding='utf-8'))
            if prior.get('context_sha256') != digest(row) or prior.get('teacher_identity_sha256') != identity_hash:
                raise ValueError('Existing teacher label belongs to another experiment')
            if prior.get('engineering_error'):
                raise RuntimeError('Previous teacher engineering error retained: ' + row['id'])
        else:
            todo.append(row)
    if todo:
        with mp.get_context('spawn').Pool(workers, _init_teacher, (identity_hash,)) as pool:
            for i, result in enumerate(pool.imap_unordered(_label, todo), 1):
                path = directory / (hashlib.sha256(result['id'].encode()).hexdigest() + '.json')
                write_once(path, result)
                if result.get('engineering_error'):
                    raise RuntimeError('Teacher engineering error retained: ' + result['id'])
                if i % 25 == 0 or i == len(todo):
                    print('TEACHER %d/%d new labels' % (i, len(todo)), flush=True)
    labels = [json.loads((directory / (hashlib.sha256(r['id'].encode()).hexdigest() + '.json')).read_text(encoding='utf-8'))
              for r in rows]
    if len(list(directory.glob('*.json'))) != len(rows):
        raise ValueError('Unlisted teacher labels in output directory')
    write_once(out / 'labels.json', labels)
    failures = Counter(r.get('reason', 'UNKNOWN') for r in labels if not r.get('ok'))
    write_once(out / 'label_summary.json', {'total': len(labels), 'usable': sum(bool(r.get('ok')) for r in labels),
                                          'failure_counts': dict(failures), 'teacher_identity_sha256': identity_hash})
    return labels


def fit_model(labels, identity, out):
    out = Path(out)
    model_path = out / 'controller.npz'
    teacher = Teacher2091()
    gates = json.loads((ROOT / 'data/surrogate/controller.json').read_text(encoding='utf-8'))['gate_config']
    for split, minimum in [('train', gates['min_train_samples']), ('validation', gates['min_validation_samples']),
                           ('test', gates['min_test_samples'])]:
        if sum(r.get('ok', False) and r['split'] == split for r in labels) < minimum:
            raise RuntimeError('Insufficient usable true-OCP labels: ' + split)
    pending_npz, pending_json = out / 'controller.pending.npz', out / 'controller.pending.json'
    if model_path.exists() and model_path.with_suffix('.json').exists():
        metadata = json.loads(model_path.with_suffix('.json').read_text(encoding='utf-8'))
        if metadata.get('teacher_identity_sha256') != digest(identity) or metadata['dataset_sha256'] != sha256(out / 'labels.json'):
            raise ValueError('Existing fitted model has a different identity')
        if metadata['model_sha256'] != sha256(model_path):
            raise ValueError('Fitted model bytes changed')
    else:
        if pending_json.exists():
            metadata = json.loads(pending_json.read_text(encoding='utf-8'))
            candidate = model_path if model_path.exists() else pending_npz
            if metadata.get('teacher_identity_sha256') != digest(identity) or \
                    metadata['dataset_sha256'] != sha256(out / 'labels.json') or \
                    not candidate.exists() or metadata['model_sha256'] != sha256(candidate):
                raise ValueError('Interrupted model fit has a different identity or corrupt bytes')
        else:
            if model_path.exists():
                raise ValueError('Model without metadata or recoverable checkpoint')
            if pending_npz.exists():
                # Preserve an interrupted, unpublished write before deterministic refitting.
                pending_npz.rename(out / ('controller.interrupted-%d.npz' % time.time_ns()))
            arrays, metadata = fit(teacher, labels, 'aligned', sha256(out / 'labels.json'),
                                  'FRESH_2089_TRUE_PRE_POST_OCP', gates)
            np.savez(pending_npz, **arrays)
            metadata.update(model_sha256=sha256(pending_npz), label_files=[str(out / 'labels.json')],
                        teacher_identity_sha256=digest(identity), candidate_count=2089,
                        candidate_rule='all_retained_2089_exclude_01351_00081', fitted_fresh=True,
                        candidate_ids_sha256=digest(allowed_ids()), physical=teacher.physical)
            write_once(pending_json, metadata)
        if not model_path.exists():
            pending_npz.replace(model_path)
        write_once(model_path.with_suffix('.json'), metadata)
    model = SurrogateController.load(model_path, teacher.db, teacher.mission, teacher.physical,
                                    {'mission_sha256': teacher.mission.config_path,
                                     'trajectory_sha256': teacher.mission.path(teacher.physical['trajectory'])})
    return teacher, model, model_path


def qualify(teacher, model, model_path, labels, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    safety = objective_safety(runtime_config(ROOT)['safety_options'], 'aligned', 'minimal_first')
    input_identity = {'model_sha256': sha256(model_path),
                      'model_metadata_sha256': sha256(model_path.with_suffix('.json')),
                      'labels_sha256': digest(labels), 'safety': safety}
    write_once(out / 'input_identity.json', input_identity)
    if (out / 'AB_metrics.json').exists():
        report = json.loads((out / 'AB_metrics.json').read_text(encoding='utf-8'))
        manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
        if report['model_sha256'] != model.metadata['model_sha256'] or manifest['labels_sha256'] != digest(labels):
            raise ValueError('Existing qualification has a different model or label identity')
        return report
    started = time.perf_counter()
    corrector = PostCorrector(teacher.plant, safety)
    gate = model.metadata['gate_config']
    splits = {}
    for split in ('validation', 'test'):
        all_rows = [r for r in labels if r['split'] == split]
        good = [r for r in all_rows if r.get('ok')]
        checkpoint = out / (split + '_metrics.json')
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding='utf-8'))
            if saved['input_identity_sha256'] != digest(input_identity):
                raise ValueError('Qualification checkpoint identity changed')
            splits[split] = saved['metrics']
            continue
        splits[split] = {'expected_samples': len(all_rows), 'actual_samples': len(good),
                         'teacher_failure_count': len(all_rows) - len(good),
                         'methods': evaluate(teacher, model, corrector, good)}
        write_once(checkpoint, {'input_identity_sha256': digest(input_identity), 'metrics': splits[split]})
    checks = {}
    fractions = {}
    for split in ('validation', 'test'):
        data = splits[split]
        corrected = data['methods']['corrected_network']
        fractions[split] = corrected['accepted'] / data['expected_samples'] if data['expected_samples'] else 0.
        checks[split + '_samples'] = data['actual_samples'] >= gate['min_' + split + '_samples']
        checks[split + '_corrected_dense_failures_zero'] = corrected['independent_dense_failures'] == 0
        checks[split + '_corrected_usable_fraction_ok'] = fractions[split] >= .9
    raw = splits['test']['methods']['raw_network']
    corrected = splits['test']['methods']['corrected_network']
    tw = splits['test']['methods']['teacher']['wall_s'].get('mean')
    fw = corrected['wall_s'].get('mean')
    accuracy = {
        'test_raw_planned_mach_mae': {'value': raw['planned_mach_error'].get('mae'), 'threshold': gate['planned_mach_mae_max'], 'kind': 'max'},
        'test_raw_alpha_rmse_deg': {'value': raw['alpha_error_deg'].get('rmse'), 'threshold': gate['alpha_rmse_deg_max'], 'kind': 'max'},
        'test_raw_alpha_abs_p95_deg': {'value': raw['alpha_error_deg'].get('abs_p95'), 'threshold': gate['alpha_abs_p95_deg_max'], 'kind': 'max'},
        'speedup': {'value': tw / fw if tw and fw else None, 'threshold': gate['min_speedup'], 'kind': 'min'},
    }
    for metric in accuracy.values():
        metric['passed'] = bool(metric['value'] is not None and
                                (metric['value'] >= metric['threshold'] if metric['kind'] == 'min' else metric['value'] <= metric['threshold']))
    physical_passed, accuracy_passed = all(checks.values()), all(x['passed'] for x in accuracy.values())
    report = {'status': 'COMPLETE', 'objective': 'aligned', 'model': str(model_path),
              'model_sha256': model.metadata['model_sha256'], 'control_contract': teacher.contract,
              'splits': splits, 'checks': checks, 'P1_physical_gate_passed': physical_passed,
              'P1_physical_gate_status': 'PASSED' if physical_passed else 'FAILED',
              'accuracy_gates_reported': accuracy, 'accuracy_gate_passed': accuracy_passed,
              'qualification_passed': physical_passed and accuracy_passed,
              'corrected_usable_fraction': fractions, 'min_usable_fraction': .9,
              'timing_note': 'Teacher wall times include parallel label-generation contention; the speedup metric is not an isolated same-load benchmark.',
              'evaluation_role': 'FRESH_2089_SURROGATE_QUALIFICATION_NOT_FINAL_RL_GENERALIZATION',
              'wall_s': time.perf_counter() - started}
    manifest = {'schema': 'conference-2091-qualification/1', 'status': 'COMPLETE',
                'source_sha256': {str(model_path): sha256(model_path),
                                  str(model_path.with_suffix('.json')): sha256(model_path.with_suffix('.json'))},
                'labels_sha256': digest(labels), 'config': {'objective': 'aligned',
                    'fast_safety': {k: safety[k] for k in QUALIFIED_KEYS if k in safety}},
                'control_contract': teacher.contract, 'gates': gate,
                'gate_status': 'PASSED' if report['qualification_passed'] else 'FAILED'}
    write_once(out / 'manifest.json', manifest)
    write_once(out / 'AB_metrics.json', report)
    return report


def run(protocol, source_results, out, workers):
    if isinstance(protocol, (str, Path)):
        protocol = json.loads(Path(protocol).read_text(encoding='utf-8'))
    if workers < 1:
        raise ValueError('workers must be positive')
    out = Path(out).resolve()
    if ROOT not in out.parents:
        raise ValueError('Model/qualification output must be inside source root for existing guard provenance')
    spec = protocol['surrogate']
    if protocol['mission_s'] != MISSION_S or protocol['mission_config'] != 'configs/mission_300s.yaml':
        raise ValueError('Independent 300 s mission identity required')
    if spec != SPEC:
        raise ValueError('Surrogate specification differs from the reviewed frozen design')
    out.mkdir(parents=True, exist_ok=True)
    rows, context_manifest = collect_contexts(source_results, out, spec)
    identity = teacher_identity(protocol, context_manifest)
    identity['execution'] = {'workers': workers, 'thread_limits': {
        key: os.environ[key] for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}}
    labels = label_contexts(rows, identity, out, workers)
    teacher, model, model_path = fit_model(labels, identity, out)
    report = qualify(teacher, model, model_path, labels, out / 'qualification')
    result = {'status': 'COMPLETE' if report['qualification_passed'] else 'QUALIFICATION_FAILED',
              'model_path': str(model_path), 'model_sha256': sha256(model_path),
              'qualification_path': str(out / 'qualification/AB_metrics.json'),
              'teacher_identity_sha256': digest(identity), 'labels_sha256': sha256(out / 'labels.json')}
    write_once(out / 'stage_result.json', result)
    if not report['qualification_passed']:
        raise RuntimeError('Fresh surrogate qualification failed; original labels/model/report retained')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--source-results', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=48)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.protocol.read_text(encoding='utf-8')),
                         args.source_results, args.out, args.workers)), flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
