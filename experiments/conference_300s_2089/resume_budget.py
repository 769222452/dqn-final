"""Explicit inheritance of unchanged physics/labels after the 80 -> 300 budget amendment.

The stopped parent is never edited. Original job receipts retain their original
identity. A new checkpoint identity records the amended training definition and
an import manifest links it to the byte-verified parent checkpoint and evidence.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.conference_300s_2089 import common, policy_stage as P

PARENT_COMMIT = 'd711c2c93bb4f9d7a620f21d33dd211142e1c3ea'
BASE = 'experiments/conference_300s_2089/'


def relocate_runtime(config, model):
    """Only relocate the two artifact paths; preserve all control settings."""
    result = deepcopy(config)
    result['surrogate'] = str(Path(model).absolute())
    result['safety_options']['lookahead_qualification_report'] = str(
        Path(model).absolute().parent / 'qualification/AB_metrics.json')
    return result


def copy_proxy(source, destination):
    """Regular in-repository files are required by Mission.path/LookaheadGuard."""
    source, destination = Path(source), Path(destination)
    if any(p.is_symlink() for p in source.rglob('*')) or source.is_symlink():
        raise ValueError('Parent proxy must contain regular files, not symlinks')
    shutil.copytree(source, destination)
    expected = {p.relative_to(source).as_posix(): common.sha256(p)
                for p in source.rglob('*') if p.is_file()}
    verify_proxy(destination, expected)
    return expected


def verify_proxy(destination, expected):
    destination = Path(destination)
    paths = list(destination.rglob('*'))
    if destination.is_symlink() or any(p.is_symlink() for p in paths):
        raise ValueError('Imported proxy must be local regular files')
    actual = {p.relative_to(destination).as_posix(): common.sha256(p)
              for p in paths if p.is_file()}
    if actual != expected:
        raise ValueError('Copied proxy or qualification bytes differ')


def validate_protocol(before, after):
    expected = deepcopy(before)
    if expected['training']['iterations'] != 80:
        raise ValueError('Expected original 80-iteration parent')
    expected['training'].update(iterations=300, early_stop_no_accept=12, clean_sweep_stop=False)
    if after != expected:
        raise ValueError('Only the authorized cap and early-stop amendment is permitted')


def validated_state(run):
    st = P.load(run / 'state.json')
    bound = P.load(run / 'identity.json')
    cp = run / 'checkpoints' / ('state_%06d.json' % st['iteration'])
    if P.load(cp) != {'identity_sha256': P.object_sha(bound), 'state': st}:
        raise ValueError('Parent checkpoint identity/content mismatch')
    if st.get('mission_s') != 300 or len(st['history']) != st['iteration'] or \
            [r['iteration'] for r in st['history']] != list(range(st['iteration'])):
        raise ValueError('Parent history or mission is incomplete')
    result = deepcopy(st)
    reason = P.no_accept_stop(st['history'])
    # Under the amended rule an earlier clean-sweep stop must not end training.
    if not reason:
        result.pop('converged', None)
    elif not result.get('converged'):
        result['converged'] = {'iteration': st['iteration'] - 1, 'reason': reason, 'G': st['G']}
    else:
        result['converged']['reason'] = reason
    return result, bound, cp


def validate_parent(parent, protocol, scenarios):
    parent = Path(parent).resolve()
    source = parent.parents[1]
    ident = P.load(parent / 'identity.json')
    if ident['source_commit'] != PARENT_COMMIT:
        raise ValueError('Wrong parent source revision')
    if P.load(parent / 'PIPELINE.json')['status'] not in ('INTERRUPTED', 'COMPLETE'):
        stop = P.load(parent / 'OPERATOR_STOP.json')
        if stop.get('job_id') != '39305507' or stop.get('scheduler_state') != 'CANCELLED' or \
                stop.get('allocation_released') is not True or stop.get('reason') != 'user_budget_amendment':
            raise ValueError('Parent allocation must be stopped before importing')
    for stage in (parent / 'stages').glob('*/state.json'):
        if P.load(stage).get('status') == 'FAILED':
            raise ValueError('A failed parent stage requires review: ' + str(stage))
    validate_protocol(P.load(source / BASE / 'protocol.json'), P.load(protocol))
    if common.sha256(scenarios) != ident['scenarios_sha256']:
        raise ValueError('Evaluation scenarios changed')
    # Verify every file bound by the parent, then require identical underlying
    # physics, learning algorithm, configuration, database and model assets.
    for rel, digest in ident['files'].items():
        if common.sha256(source / rel) != digest:
            raise ValueError('Parent source changed: ' + rel)
        if not rel.startswith(BASE) and common.sha256(ROOT / rel) != digest:
            raise ValueError('Physics/learning asset changed: ' + rel)
    model = parent / 'surrogate/controller.npz'
    from experiments.conference_300s_2089.run_pipeline import require_qualified
    require_qualified(model)
    for mode in P.MODES:
        _, current = P.common_context(protocol, scenarios, model, mode)
        # Original smoke receipt binds the previous numeric environment/runtime.
        old_modes = list((parent / 'train').glob(mode + '_s*/identity.json'))
        if not old_modes:
            raise ValueError('No parent training identity for mode ' + mode)
        old = P.load(old_modes[0])['experiment']
        for key in ('numeric_environment', 'runtime', 'model_sha256', 'model_metadata_sha256',
                    'qualification_sha256', 'qualification_manifest_sha256'):
            if current[key] != old[key]:
                raise ValueError('Parent execution identity differs: ' + key)
        P.require_smoke(parent, old, mode)
    return ident


def verify_inheritance(out, protocol, scenarios):
    out = Path(out)
    receipt = P.load(out / 'INHERITED.json')
    parent = Path(receipt['parent_output'])
    validate_parent(parent, protocol, scenarios)
    if receipt['new_source_commit'] != common.source_revision() or \
            receipt['protocol_sha256'] != common.sha256(protocol):
        raise ValueError('Budget import revision/protocol mismatch')
    if ROOT.resolve() not in (out / 'surrogate').resolve().parents:
        raise ValueError('Imported proxy escapes the current source root')
    verify_proxy(out / 'surrogate', receipt['copied_proxy_sha256'])
    for rel, digest in receipt['parent_artifact_sha256'].items():
        if common.sha256(parent / rel) != digest:
            raise ValueError('Inherited evidence changed: ' + rel)
    return receipt


def import_run(parent, out, protocol, scenarios):
    parent, out = Path(parent).resolve(), Path(out).resolve()
    if out.exists():
        return verify_inheritance(out, protocol, scenarios)
    if parent == out or parent in out.parents or out in parent.parents:
        raise ValueError('Parent and continuation outputs must be separate')
    validate_parent(parent, protocol, scenarios)
    staging = out.with_name(out.name + '.import-' + uuid.uuid4().hex)
    staging.mkdir(parents=True)
    copied_proxy = copy_proxy(parent / 'surrogate', staging / 'surrogate')
    spec = P.settings(P.load(protocol))
    receipt = {'schema': 'explicit-budget-inheritance/1',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'parent_output': str(parent),
        'parent_source_commit': PARENT_COMMIT, 'new_source_commit': common.source_revision(),
        'protocol_sha256': common.sha256(protocol), 'new_training': spec, 'runs': [],
        'parent_artifact_sha256': {}, 'copied_proxy_sha256': copied_proxy,
        'artifact_relocation': {'old_model': str(parent / 'surrogate/controller.npz'),
                                'new_model': str(out / 'surrogate/controller.npz'),
                                'qualification_bytes_unchanged': True},
        'evidence_note': 'Inherited records retain original source/identity. Only new checkpoint identity and stop status are amended; no completed iteration is rerun.'}
    # Hash all retained parent data once; exclude only locks and incomplete temp
    # files. Completed proof records/failed branches and interrupted work remain.
    for path in sorted(parent.rglob('*')):
        if path.is_file() and path.suffix not in ('.lock', '.tmp'):
            receipt['parent_artifact_sha256'][path.relative_to(parent).as_posix()] = common.sha256(path)
    model = staging / 'surrogate/controller.npz'
    for mode in P.MODES:
        config, _ = P.common_context(protocol, scenarios, model, mode)
        config = relocate_runtime(config, out / 'surrogate/controller.npz')
        identity = common.identity(protocol, scenarios, model, config)
        for seed in P.SEEDS:
            old = parent / 'train' / (mode + '_s%d' % seed)
            if not (old / 'state.json').exists():
                continue
            state, old_bound, cp = validated_state(old)
            if old_bound['seed'] != seed or old_bound['mode'] != mode or old_bound['training'] != \
                    P.load(parent.parents[1] / BASE / 'protocol.json')['training']:
                raise ValueError('Parent training definition mismatch')
            dest = staging / 'train' / old.name
            dest.mkdir(parents=True)
            bound = P.training_identity(identity, seed, mode, spec)
            P.bind(dest / 'identity.json', bound)
            common.write_json(dest / 'state.json', state)
            common.write_json(dest / 'checkpoints' / cp.name,
                {'identity_sha256': P.object_sha(bound), 'state': state})
            imported = {'parent_run': str(old), 'parent_state_sha256': common.sha256(old / 'state.json'),
                'parent_checkpoint_sha256': common.sha256(cp),
                'parent_identity_sha256': common.sha256(old / 'identity.json'),
                'inherited_iterations': state['iteration'], 'new_state_sha256': common.sha256(dest / 'state.json'),
                'old_converged': P.load(old / 'state.json').get('converged'),
                'new_converged': state.get('converged')}
            common.write_json(dest / 'IMPORTED_STATE.json', imported)
            for i in range(state['iteration']):
                original = old / ('iter_%03d' % i)
                if not original.is_dir():
                    raise ValueError('Missing completed iteration evidence: ' + str(original))
                (dest / original.name).symlink_to(original, target_is_directory=True)
            receipt['runs'].append(dict(mode=mode, seed=seed, **imported))
    common.write_json(staging / 'INHERITED.json', receipt)
    # Atomic publication; an interrupted import leaves a separate staging folder.
    os.rename(staging, out)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'out', 'protocol', 'scenarios'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    result = import_run(args.parent, args.out, args.protocol, args.scenarios)
    print(json.dumps({'status': 'BUDGET_INHERITANCE_VERIFIED',
        'max_iterations': 300, 'no_acceptance_patience': 12,
        'resumed': [{k: x[k] for k in ('mode', 'seed', 'inherited_iterations')} for x in result['runs']]}), flush=True)


if __name__ == '__main__':
    main()
