"""Evidence contracts for the paired driver. These checks never evaluate a controller."""
from __future__ import annotations

from pathlib import Path
import os

import numpy as np

from target_rl.plan_identity import (content_hash, dependency_manifest, file_manifest, file_sha256,
                                     runtime_versions, source_identity)
from .paired_evidence import strict_json, validate_manifest


def check_policy_contract(policy, cfg):
    from .policy_control import DELTA, OBS_DIM, SPEC, CYCLE, bounds

    hidden = policy['hidden']
    if type(hidden) is not int or hidden < 1:
        raise ValueError("invalid hidden dimension")
    def array(name, value, shape):
        arr = np.asarray(value)
        if arr.dtype.kind not in 'iuf' or arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"invalid {name} shape or values, expected {shape}")
        return arr

    array('obs_mean', policy['obs_mean'], (OBS_DIM,))
    if (array('obs_std', policy['obs_std'], (OBS_DIM,)) <= 0).any():
        raise ValueError("nonpositive feature scale")
    sizes = (OBS_DIM, hidden, hidden, 6)
    shapes = [(n, m) if not bias else (m,) for n, m in zip(sizes, sizes[1:]) for bias in (False, True)]
    for head in ('plan_head', 'correction_head'):
        if len(policy[head]) != len(shapes):
            raise ValueError(f"invalid {head} depth")
        for value, shape in zip(policy[head], shapes):
            array(head, value, shape)
    for key, expected in [('bounds', np.array(bounds(cfg))), ('delta', DELTA),
                          ('phases', np.asarray(SPEC['phases'])), ('cycle_s', np.asarray(CYCLE))]:
        if not np.array_equal(array(key, policy[key], expected.shape), expected):
            raise ValueError(f"policy {key} differs from the evaluation contract")


def check_label_identity(planner, model, margin):
    if planner['drag_model_sha256'] != model['sha256']:
        raise ValueError("plan labels use a different teacher")
    if planner['certifier_q_margin'] != margin:
        raise ValueError("plan labels use a different certifier_q_margin")


def controller_contracts(methods, models, baseline, margin):
    contracts = {}
    for name in methods:
        if name == baseline:
            contracts[name] = dict(kind='legacy_pc')
        elif models[name]['schema'].startswith('v4r-mbrl-policy/'):
            m = models[name]
            contracts[name] = dict(kind='mbrl_policy', policy_sha256=m['sha256'],
                                   certifier_q_margin=m['certifier_q_margin'])
        else:
            contracts[name] = dict(kind='legacy_pc_learned_drag', model_sha256=models[name]['sha256'],
                                   certifier_q_margin=margin)
    return contracts


def evaluation_metadata(root, cfg, methods):
    """Active evaluation contract, also used for rereading cached evidence."""
    region = cfg['v4r']['region_file']
    features = ['altitude', 'speed', 'flight_path_angle', 'mission_time', 'remaining_range',
                'speed_minus_target', 'local_density_ratio', 'dynamic_pressure_ratio',
                'estimated_lift_scale', 'estimated_drag_scale', 'previous_density_ratio',
                'target_range', 'target_speed', 'predicted_range_error', 'predicted_speed_error',
                'current_morph', 'lift_request', 'prediction_age', 'prediction_valid',
                'phase_1', 'phase_2', 'phase_3', 'current_morph_again', 'estimated_drag_scale_minus_one',
                'previous_r1', 'previous_r2', 'previous_r3', 'previous_w1', 'previous_w2', 'previous_w3']
    return dict(target_region=file_manifest(root, [region]),
                **({'protocol_sha256': file_sha256(
                    root/'experiments/v4r/mbrl_policy_20261208/PROTOCOL.md')}
                   if any(name.startswith('mbrl_') for name in methods) else {}),
                policy_feature_order=features, feature_units='dimensionless after source-defined scaling',
                timing_units='wall seconds')


def evaluation_manifest(root, cfg, cases, methods, controllers, models, workers):
    validate_manifest(cases, methods)
    deps = dependency_manifest(cfg, root, active_only=True)
    return dict(schema='learned-drag-evaluation-manifest/1', cases=cases, methods=list(methods),
                controllers=controllers, models=models, resolved_config=cfg, config_sha256=content_hash(cfg),
                source=source_identity(root), dependencies=deps, **evaluation_metadata(root, cfg, methods),
                runtime=runtime_versions(), configured_workers=workers,
                scheduler_allocation={key: os.environ.get(key) for key in
                                      ('SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK', 'SLURM_JOB_CPUS_PER_NODE',
                                       'SLURM_MEM_PER_NODE')})


def verify_selection(dev_result, paths):
    """The selection result binds exact bytes and the model content scored on dev."""
    recorded = dev_result['opened']['models']
    for name, path in paths.items():
        ident = recorded[name]
        if file_sha256(Path(path)) != ident['file_sha256']:
            raise ValueError(f"file differs from dev evaluation: {name}")
        policy = strict_json(Path(path).read_text(encoding='utf-8'))
        digest = content_hash({k: v for k, v in policy.items() if k != 'sha256'})
        if (policy['sha256'] != digest or ident['sha256'] != digest
                or ident['schema'] != policy['schema']):
            raise ValueError(f"model identity differs from dev evaluation: {name}")
    return recorded


def verify_development_split(result, manifest_path, *, expected_cfg=None, expected_cases=None,
                             expected_root=None, require_manifest=False):
    """Check the frozen selection cohort before looking at the winning score."""
    opened, summary = result['opened'], result['summary']
    expected = {'strong_pc_morph', 'mbrl_v1', 'mbrl_v2', 'mbrl_v3'}
    if (opened['seeds'] != [68000, 68015] or opened['cases'] != 32
            or summary['cases'] != 32 or summary['scenarios'] != 16
            or len(opened['methods']) != len(expected) or set(opened['methods']) != expected
            or set(summary['methods']) != expected or set(opened['models']) != expected - {'strong_pc_morph'}
            or opened.get('development_reuse_of_configured_split') is not False):
        raise ValueError("unexpected development split, method set or denominator")
    for name, row in summary['methods'].items():
        strata = row['by_stratum']
        if set(strata) != {'F', 'M'} or any(
                len(pair) != 2 or type(pair[0]) is not int or not 0 <= pair[0] <= 16 or pair[1] != 16
                for pair in strata.values()):
            raise ValueError(f"invalid development stratum counts: {name}")
        if (type(row['hits']) is not int or row['hits'] != sum(pair[0] for pair in strata.values())
                or row['hit_rate'] != row['hits'] / 32):
            raise ValueError(f"inconsistent development hit count: {name}")
    if 'manifest_sha256' in opened or manifest_path.exists():
        manifest = strict_json(manifest_path.read_text(encoding='utf-8'))
        if content_hash(manifest) != opened.get('manifest_sha256'):
            raise ValueError("development manifest digest mismatch")
        cases = validate_manifest(manifest['cases'], manifest['methods'])
        case_ids = {f'ld_{seed}_{s}' for seed in range(68000, 68016) for s in 'FM'}
        if (set(cases) != case_ids or any(c['scenario']['seed'] != int(k.split('_')[1]) for k, c in cases.items())
                or manifest['methods'] != opened['methods'] or manifest['models'] != opened['models']):
            raise ValueError("development manifest differs from the registered cases or models")
        if expected_cfg is not None and (manifest.get('resolved_config') != expected_cfg
                                          or manifest.get('config_sha256') != content_hash(expected_cfg)):
            raise ValueError('development configuration differs from the frozen experiment')
        if expected_cases is not None and manifest['cases'] != expected_cases:
            raise ValueError('development case targets or scenarios differ from the frozen sampler')
        if expected_root is not None:
            root = Path(expected_root)
            current_source = source_identity(root)
            if (manifest.get('source') != current_source
                    or manifest.get('dependencies') != dependency_manifest(expected_cfg, root, active_only=True)
                    or manifest.get('target_region') != file_manifest(root, [expected_cfg['v4r']['region_file']])
                    or manifest.get('protocol_sha256') != file_sha256(
                        root/'experiments/v4r/mbrl_policy_20261208/PROTOCOL.md')):
                raise ValueError('development source, target region, or protocol differs from the frozen experiment')
        return 'BOUND_AT_OPENING'
    if require_manifest:
        raise ValueError('development selection requires a manifest bound at opening')
    return 'HISTORICAL_COHORT_ONLY'


def collection_manifest(root, cfg, cases, stage, collection, models, workers):
    validate_manifest(cases, [stage])
    return dict(schema='learned-drag-collection/1', stage=stage, cases=cases, collection=collection,
                models=models, resolved_config=cfg, config_sha256=content_hash(cfg), source=source_identity(root),
                dependencies=dependency_manifest(cfg, root, active_only=True),
                target_region=file_manifest(root, [cfg['v4r']['region_file']]), runtime=runtime_versions(),
                configured_workers=workers)


def verify_collection_index(index, folder, stage):
    family = {'telemetry': 'v4r-drag-telemetry', 'collect': 'v4r-mbrl-plan-data'}[stage]
    path = folder/'collection_manifest.json'
    if index['schema'] == family+'/1' and not path.exists() and 'manifest_sha256' not in index:
        return 'HISTORICAL_INDEX_ONLY'
    if index['schema'] not in (family+'/2', family+'/3', family+'/4'):
        raise ValueError("unexpected collection index schema")
    if index['schema'] in (family+'/3', family+'/4'):
        label = index.get('label_contract')
        is_validated = index['schema'] == family+'/4'
        if stage != 'collect' or not isinstance(label, dict) or \
                label.get('schema') != ('v4r-teacher-label-status/2' if is_validated else
                                        'v4r-teacher-label-status/1') or \
                label.get('diagnostics') is not True or \
                type(label.get('recovery_teacher')) is not bool or \
                (is_validated and label.get('clipped_target_validation') !=
                 'same_state_nominal_complete_feasible_nonworsening'):
            raise ValueError('diagnostic collection has no explicit label contract')
        if any(not isinstance(f.get('label_status_counts'), dict) or
               any(type(v) is not int or v < 0 for v in f['label_status_counts'].values()) or
               sum(f['label_status_counts'].values()) != f['n_plans'] or
               set(f['label_status_counts']) - ({
                   'ACCEPTED_IMPROVEMENT', 'FEASIBLE_HOLD', 'FAILED_HOLD',
                   'NOMINAL_CANDIDATE_ONLY', 'CLIPPED_TARGET_REJECTED'} if is_validated else {
                   'ACCEPTED_IMPROVEMENT', 'FEASIBLE_HOLD', 'FAILED_HOLD',
                   'NOMINAL_CANDIDATE_ONLY'}) for f in index['flights']):
            raise ValueError('diagnostic collection label counts are missing or invalid')
    manifest = strict_json(path.read_text(encoding='utf-8'))
    if manifest['schema'] != 'learned-drag-collection/1' or content_hash(manifest) != index['manifest_sha256']:
        raise ValueError("collection manifest digest mismatch")
    source = manifest['source']
    indexed_source = index['source']
    if (manifest['stage'] != stage or source['commit'] != indexed_source['commit']
            or type(indexed_source.get('source_clean')) is not bool
            or source['source_clean'] is not indexed_source['source_clean']
            or content_hash(manifest['resolved_config']) != manifest['config_sha256']
            or any(index[k] != v for k, v in manifest['collection'].items())):
        raise ValueError("collection index differs from opening")
    cases = validate_manifest(manifest['cases'], [stage])
    actual = [f['case'] for f in index['flights']]
    lo, hi = index['seeds']
    if (len(actual) != len(cases) or set(actual) != set(cases)
            or set(actual) != {f'ld_{n}_{s}' for n in range(lo, hi+1) for s in 'FM'}):
        raise ValueError("missing, repeated or unexpected collection case")
    if any(type(c.get('scenario', {}).get('seed')) is not int
           or c['scenario']['seed'] != int(cid.split('_')[1]) for cid, c in cases.items()):
        raise ValueError("collection case ID disagrees with its scenario seed")
    return 'BOUND_AT_OPENING'
