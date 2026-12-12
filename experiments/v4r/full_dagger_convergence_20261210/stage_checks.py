"""Verification shared by new records, interrupted runs, and selection.

All checks operate on existing files. No worker is ever dispatched here.
"""
from __future__ import annotations

from collections import Counter
import math
import numpy as np

from target_rl import config
from target_rl.plan_identity import content_hash, file_manifest, file_sha256
from target_rl.v4r.paired_evidence import strict_json
from target_rl.v4r.paired_identity import controller_contracts, evaluation_metadata, verify_collection_index
from target_rl.v4r.policy_control import verify_policy, policy_fit_counts, STATUS_SCHEMA
import v4r_learned_drag as paired


def read(path):
    return strict_json(path.read_text(encoding='utf-8'))


def same(actual, expected, label):
    # Equality in Python accepts e.g. True for 1. Canonical hashes do not.
    if content_hash(actual) != content_hash(expected):
        raise ValueError(f'{label} differs from verified inputs')


def check_manifest(manifest, p, identity, cohort):
    source = manifest['source']
    if (source['commit'] != identity['source_commit'] or source['tree'] != identity['source_tree']
            or source['source_clean'] is not True or source['sha256'] != identity['source_files_sha256']
            or content_hash(source['files']) != source['sha256']
            or manifest['config_sha256'] != identity['resolved_config_sha256']
            or content_hash(manifest['resolved_config']) != manifest['config_sha256']
            or manifest['configured_workers'] != p['workers']
            or content_hash(manifest['cases']) != cohort):
        raise ValueError('unbound source, configuration or scenario cohort')
    same(manifest['dependencies'], identity['physical_dependencies'], 'physical dependencies')
    same(manifest['runtime'], identity['runtime'], 'runtime')


def model_binding(path, model):
    return dict(schema=model['schema'], sha256=model['sha256'], file_sha256=file_sha256(path))


def collection(folder, p, identity, seed, previous, previous_path, teacher):
    idx = read(folder/'index.json')
    if (idx['schema'] != p['collection_schema'] or idx['seeds'] != p['training_seed_ranges'][str(seed)]
            or idx['label_contract']['schema'] != p['label_contract']
            or idx['label_contract']['recovery_teacher'] is not False
            or idx.get('repeat_training_scenarios', False) is not (previous is not None)):
        raise ValueError('wrong collection mode, label contract or seed range')
    binding = verify_collection_index(idx, folder, 'collect')
    if binding != 'BOUND_AT_OPENING':
        raise ValueError('unbound training data')
    manifest = read(folder/'collection_manifest.json')
    check_manifest(manifest, p, identity, identity['scenario_cohorts'][str(seed)])
    region = manifest['resolved_config']['v4r']['region_file']
    same(manifest['target_region'], file_manifest(paired.ROOT, [region]), 'collection target region')
    models = {'drag_model': teacher}
    actor = dict(kind='planner')
    if previous is not None:
        actor = dict(kind='policy', policy_sha256=previous['sha256'])
        models['policy'] = model_binding(previous_path, previous)
    same(idx['actor'], actor, 'collection actor')
    same(idx['planner'], dict(drag_model_sha256=teacher['sha256'],
                             certifier_q_margin=p['certifier_q_margin']), 'planner')
    same(manifest['models'], models, 'collection model files')
    paired.verify_sample_files(folder, idx)
    return idx, dict(seeds=idx['seeds'], source=idx['source'], actor=actor, binding=binding,
                     index_sha256=file_sha256(folder/'index.json'))


def check_model(path, seed, p, teacher, inputs, indices):
    model = verify_policy(read(path), cfg=config.load())
    if (model['schema'] != STATUS_SCHEMA or model['seed'] != seed
            or model['certifier_q_margin'] != p['certifier_q_margin']
            or model['drag_model']['sha256'] != teacher['sha256']):
        raise ValueError('policy schema, teacher or fit configuration mismatch')
    same(model['fit_identity'], dict(plan_data=inputs, id=content_hash(inputs), fit_seed=seed,
         repeated_scenarios=True, label_contract=dict(schema=p['label_contract'],
         fit_mode='use_validated_executable_training_targets')), 'ordered policy inputs')
    counts = policy_fit_counts(model, indices)
    groups = np.unique([r['case'].rsplit('_', 1)[0] for idx in indices for r in idx['flights']
                        if r['n_plans'] >= 2])
    held = np.random.default_rng(seed).choice(groups, int(round(len(groups)*.25)), replace=False)
    same(model['holdout_scenarios'], sorted(held.tolist()), 'internal validation split')
    return model, counts


def evaluation(folder, p, identity, models, final=False):
    manifest, opening = read(folder/'manifest.json'), read(folder/'opened.json')
    split = 'test' if final else 'development'
    cohort = identity[split+'_cohort_sha256']
    check_manifest(manifest, p, identity, cohort)
    methods = ([paired.BASELINE] if final else []) + list(models)
    for key, value in evaluation_metadata(paired.ROOT, manifest['resolved_config'], methods).items():
        same(manifest[key], value, key)
    lo, hi = p[split+'_scenario_range']
    expected_models = {k:model_binding(path, model) for k,(path,model) in models.items()}
    same(manifest['models'], expected_models, 'all evaluated model files')
    controllers = controller_contracts(methods, {k:x[1] for k,x in models.items()}, paired.BASELINE, None)
    same(manifest['controllers'], controllers, 'controller contracts')
    if (manifest['schema'] != 'learned-drag-evaluation-manifest/1'
            or opening['methods'] != methods or opening['seeds'] != [lo, hi]
            or opening['cases'] != 2*(hi-lo+1) or opening['evidence'] is not final
            or opening['development_reuse_of_configured_split'] is not False
            or opening['workers'] != p['workers'] or opening['certifier_q_margin'] is not None
            or opening['source']['commit'] != identity['source_commit']
            or opening['source']['tracked_changes'] is not False):
        raise ValueError('evaluation split, method, configuration or source mismatch')
    same(opening['bootstrap'], dict(seed=p['bootstrap_seed'], replicates=p['bootstrap_replicates']),
         'bootstrap parameters')
    paired._refuse_fit_overlap(manifest['cases'], {k:x[1] for k,x in models.items()})
    return paired.verify_evaluation(folder, manifest, opening)


def timing(path):
    times = {phase+'_seconds':None for phase in ('collection', 'fit', 'development')}
    for line in path.read_text(encoding='utf-8').splitlines():
        r = strict_json(line)
        seconds = r['seconds']
        if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('invalid stage time')
        key = r['phase']+'_seconds'
        if key not in times:
            raise ValueError('unexpected stage time')
        times[key] = (times[key] or 0.) + seconds
    return times


def counts(idx):
    return dict(collected_flights=len(idx['flights']),
                collected_plans=sum(f['n_plans'] for f in idx['flights']),
                skipped_short_flights=sum(f['n_plans'] < 2 for f in idx['flights']),
                collection_failure_categories=dict(Counter(f['category'] for f in idx['flights'])))


def check_row(row, p, seed, i):
    denom = 2*(p['development_scenario_range'][1]-p['development_scenario_range'][0]+1)
    hits = row['development_hits']
    if (type(hits) is not int or not 0 <= hits <= denom or row['development_cases'] != denom
            or row['development_hit_rate'] != hits/denom or row['seed'] != seed
            or row['generation'] != i or row['round'] != f'R{i-1}'):
        raise ValueError('generation seed, count or rate conflicts with the frozen cohort')
