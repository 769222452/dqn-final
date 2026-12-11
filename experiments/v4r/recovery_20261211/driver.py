"""Small, separately identified V4R recovery pilot on archived *training* cases.

This runner never trains a network, selects a checkpoint, or opens the frozen
development/test cohorts. Every expensive suffix is an explicit ``pair`` call.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'src'))

from target_rl import config
from target_rl.plan_identity import (content_hash, dependency_manifest, file_manifest,
                                     file_sha256, json_value, runtime_versions, source_identity)
from target_rl.v4r.paired_evidence import strict_json, validate_manifest
from target_rl.v4r.policy_control import verify_policy
from target_rl.v4r.recovery_branch import (collect_parent_snapshots, paired_suffix,
                                           run_suffix, screen_nominal_recovery)

CONFIG = 'configs/v4r_decision_restart_s23.yaml'
FROZEN_SOURCE = '28b6f936a2d9f42debf56e15c57ea53a8ec78c5b'
V12_POLICY = '11d5ba75d75fe7c3f28e1106aec325463bb3909afe6912b963c452f780439167'
TIMES = (48, 384, 576)
MAX_CANDIDATES = 6
CODE_PATHS = ('experiments/v4r/recovery_20261211',
              'src/target_rl/v4r/recovery.py', 'src/target_rl/v4r/recovery_branch.py',
              'src/target_rl/v4r/reachability.py')


def _read(path):
    return strict_json(Path(path).read_text(encoding='utf-8'))


def _write_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(json_value(value), ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False)+'\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != body:
            raise FileExistsError(f'Existing result differs: {path}')
        return False
    temporary = path.with_name(path.name+f'.tmp-{os.getpid()}')
    if temporary.exists():
        raise FileExistsError(f'Unresolved partial write: {temporary}')
    with temporary.open('x', encoding='utf-8') as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        raise FileExistsError(f'Concurrent result write: {path}')
    temporary.rename(path)
    return True


def _pick(rows, count):
    """Take fixed quantiles of archived mismatch ratio, with no replacement."""
    rows = sorted(rows, key=lambda row: (row['ratio'], row['case']['case_id']))
    if len(rows) < count:
        raise ValueError(f'Too few archived cases for frozen pilot: {len(rows)} < {count}')
    return [rows[(2*i+1)*len(rows)//(2*count)] for i in range(count)]


def select_cases(cases, flights):
    """16 failures and 8 successes, equally split between historical F and M."""
    by_case = validate_manifest(cases, ['collect'])
    if len(flights) != len(by_case) or len({f['case'] for f in flights}) != len(flights):
        raise ValueError('Archived training flight denominator is incomplete or duplicated')
    if {f['case'] for f in flights} != set(by_case):
        raise ValueError('Archived index and manifest disagree on cases')
    groups = {}
    for f in flights:
        case = by_case[f['case']]
        ratio = case['scenario']['k_lift']/case['scenario']['k_drag']
        groups.setdefault((f['case'].rsplit('_', 1)[1], bool(f['hit'])), []).append(
            dict(case=case, historical_category=f['category'], historical_hit=f['hit'],
                 ratio=ratio))
    selected = []
    for stratum in 'FM':
        selected.extend(_pick(groups[(stratum, False)], 8))
        selected.extend(_pick(groups[(stratum, True)], 4))
    return sorted(selected, key=lambda row: row['case']['case_id'])


def _bound_config():
    value = os.environ.get('TARGET_RL_CONFIG')
    if value is not None and Path(value).as_posix() != CONFIG:
        raise ValueError(f'TARGET_RL_CONFIG must be {CONFIG}')
    os.environ['TARGET_RL_CONFIG'] = CONFIG
    cfg = config.load()
    if cfg['mission']['duration_s'] != 1200 or cfg['chain']['true_ocp_fallback'] is not True:
        raise ValueError('Recovery pilot requires the unchanged 1200 s certified chain')
    return cfg


def _inputs(archive, policy_path):
    archive = Path(archive)
    index_path, source_path = archive/'index.json', archive/'collection_manifest.json'
    if not index_path.is_file() or not source_path.is_file():
        raise FileNotFoundError('R11 collection index and manifest are required')
    index, source = _read(index_path), _read(source_path)
    if (index['schema'] != 'v4r-mbrl-plan-data/2' or source['schema'] != 'learned-drag-collection/1'
            or index['seeds'] != [80000, 80399] or index['source']['commit'] != FROZEN_SOURCE
            or source['source']['commit'] != FROZEN_SOURCE
            or content_hash(source) != index['manifest_sha256']
            or len(index['flights']) != 800 or len(source['cases']) != 800):
        raise ValueError('Input is not the frozen complete R11 training collection')
    cfg = _bound_config()
    if source['config_sha256'] != content_hash(cfg):
        raise ValueError('Current resolved configuration differs from archived R11')
    policy_path = Path(policy_path)
    policy = verify_policy(_read(policy_path))
    if policy['sha256'] != V12_POLICY:
        raise ValueError('Parent is not the frozen v12 checkpoint')
    return index, source, policy, cfg, index_path, source_path, policy_path


def _identity(cfg):
    source = source_identity(ROOT)
    if not source['source_clean']:
        raise ValueError('Commit and clean the new source before running the recovery pilot')
    return dict(source=source, resolved_config=cfg, config_sha256=content_hash(cfg),
                active_aero_library=config.library_name(cfg), runtime=runtime_versions(),
                physical_dependencies=dependency_manifest(cfg, ROOT, active_only=True),
                recovery_code=file_manifest(ROOT, CODE_PATHS))


def create(out, archive, policy_path):
    out = Path(out).resolve()
    if out.is_relative_to(ROOT):
        raise ValueError('Pilot output must be outside the source worktree')
    index, source, policy, cfg, index_path, source_path, model_path = _inputs(archive, policy_path)
    chosen = select_cases(source['cases'], index['flights'])
    manifest = dict(schema='v4r-recovery-pilot/1', stage='SELECTION_ONLY',
                    **_identity(cfg),
                    archive=dict(index_sha256=file_sha256(index_path),
                                 manifest_sha256=file_sha256(source_path),
                                 frozen_source_commit=FROZEN_SOURCE),
                    parent_policy=dict(content_sha256=policy['sha256'],
                                       file_sha256=file_sha256(model_path),
                                       path=str(model_path.resolve())),
                    selected=chosen, times=list(TIMES),
                    max_candidates_per_state=MAX_CANDIDATES,
                    final_test_opened=False)
    manifest['id'] = content_hash(manifest)
    _write_once(out/'manifest.json', manifest)
    return manifest


def _open(out):
    out = Path(out)
    manifest = _read(out/'manifest.json')
    if manifest.get('schema') != 'v4r-recovery-pilot/1' or manifest.get('id') != \
            content_hash({k: v for k, v in manifest.items() if k != 'id'}):
        raise ValueError('Pilot manifest content identity mismatch')
    cfg = _bound_config()
    if (manifest['config_sha256'] != content_hash(cfg) or
            {k: manifest[k] for k in ('source', 'resolved_config', 'config_sha256',
                                      'active_aero_library', 'runtime',
                                      'physical_dependencies', 'recovery_code')} != _identity(cfg)):
        raise ValueError('Pilot source, configuration or actual physical input changed')
    model_path = Path(manifest['parent_policy']['path'])
    if file_sha256(model_path) != manifest['parent_policy']['file_sha256']:
        raise ValueError('Frozen parent policy bytes changed')
    policy = verify_policy(_read(model_path))
    if policy['sha256'] != manifest['parent_policy']['content_sha256']:
        raise ValueError('Frozen parent policy content changed')
    return out, manifest, policy


def parent(out, case_id):
    out, manifest, policy = _open(out)
    selected = {row['case']['case_id']: row for row in manifest['selected']}
    if case_id not in selected:
        raise ValueError('Case was not frozen in pilot selection')
    folder = out/'cases'/case_id
    destination = folder/'parent.json'
    if destination.exists():
        row = _read(destination)
        if row.get('experiment_id') != manifest['id'] or row.get('case_id') != case_id:
            raise ValueError('Existing parent result has different identity')
        return row
    evidence = folder/'parent_steps.jsonl.gz'
    if evidence.exists():
        raise FileExistsError(f'Unresolved parent attempt; inspect before rerun: {evidence}')
    row = collect_parent_snapshots(selected[case_id]['case'], policy, manifest['id'], TIMES,
                                   evidence_path=evidence)
    row['experiment_id'] = manifest['id']
    row['historical_category'] = selected[case_id]['historical_category']
    row['historical_hit'] = selected[case_id]['historical_hit']
    _write_once(destination, row)
    return row


def screen(out, case_id):
    out, manifest, policy = _open(out)
    folder = out/'cases'/case_id
    row = _read(folder/'parent.json')
    if row['experiment_id'] != manifest['id']:
        raise ValueError('Parent result belongs to another experiment')
    for t, state in sorted(row['snapshots'].items(), key=lambda pair: int(pair[0])):
        destination = folder/f'screen_{t}.json'
        if not destination.exists():
            _write_once(destination, screen_nominal_recovery(state, policy, manifest['id']))


def pair(out, case_id, max_new):
    """Explicitly budget certified suffixes; existing results never rerun."""
    out, manifest, policy = _open(out)
    if max_new < 1:
        raise ValueError('max_new must be positive')
    folder = out/'cases'/case_id
    parent_row = _read(folder/'parent.json')
    if parent_row['experiment_id'] != manifest['id']:
        raise ValueError('Parent result belongs to another experiment')
    executed = 0
    for t, state in sorted(parent_row['snapshots'].items(), key=lambda pair: int(pair[0])):
        screen_row = _read(folder/f'screen_{t}.json')
        if (screen_row['experiment_id'] != manifest['id'] or
                screen_row['snapshot_hash'] != state['snapshot_hash'] or
                screen_row['certified'] is not False):
            raise ValueError('Nominal screen identity mismatch')
        base_file = folder/f'baseline_{t}.json'
        if not base_file.exists():
            if executed >= max_new:
                break
            evidence = folder/f'baseline_{t}_steps.jsonl.gz'
            if evidence.exists():
                raise FileExistsError(f'Unresolved baseline attempt: {evidence}')
            _write_once(base_file, run_suffix(state, policy, manifest['id'], evidence_path=evidence))
            executed += 1
        baseline = _read(base_file)
        for i, candidate in enumerate(screen_row['candidate_plans'][:MAX_CANDIDATES]):
            destination = folder/f'pair_{t}_{i:02d}.json'
            if destination.exists():
                continue
            if executed >= max_new:
                return executed
            evidence = folder/f'pair_{t}_{i:02d}_steps.jsonl.gz'
            if evidence.exists():
                raise FileExistsError(f'Unresolved candidate attempt: {evidence}')
            result = paired_suffix(state, policy, manifest['id'], candidate,
                                   baseline=baseline, evidence_path=evidence)
            _write_once(destination, result)
            executed += 1
    return executed


def summarize(out):
    out, manifest, policy = _open(out)
    pairs, baseline_count, reached, parent_count, screens, expected_pairs = [], 0, 0, 0, 0, 0
    for selected in manifest['selected']:
        folder = out/'cases'/selected['case']['case_id']
        parent_file = folder/'parent.json'
        if not parent_file.exists():
            continue
        parent_count += 1
        row = _read(parent_file)
        reached += len(row['snapshots'])
        for t in row['snapshots']:
            baseline_count += (folder/f'baseline_{t}.json').exists()
            screen_file = folder/f'screen_{t}.json'
            if not screen_file.exists():
                continue
            screens += 1
            screened = _read(screen_file)
            expected_pairs += len(screened['candidate_plans'][:MAX_CANDIDATES])
            for i in range(len(screened['candidate_plans'][:MAX_CANDIDATES])):
                path = folder/f'pair_{t}_{i:02d}.json'
                if path.exists():
                    pair_row = _read(path)
                    if pair_row['experiment_id'] != manifest['id']:
                        raise ValueError('Paired result belongs to another experiment')
                    pairs.append(pair_row)
    summary = dict(schema='v4r-recovery-pilot-summary/1', experiment_id=manifest['id'],
                   selected_cases=len(manifest['selected']), parent_cases=parent_count,
                   reached_states=reached, completed_screens=screens,
                   completed_baselines=baseline_count, expected_candidate_suffixes=expected_pairs,
                   completed_candidate_suffixes=len(pairs),
                   rescued_pairs=sum(row['rescued'] for row in pairs),
                   lost_pairs=sum(row['lost'] for row in pairs),
                   candidate_failure_categories=dict(Counter(row['candidate']['failure_category']
                                                             for row in pairs)),
                   stage='PILOT_PAIRS_RECORDED' if parent_count == len(manifest['selected'])
                         and screens == reached and baseline_count == reached
                         and len(pairs) == expected_pairs else 'INCOMPLETE_DIAGNOSTIC',
                   claim='Pair-level diagnostics only; no new policy or independent success rate')
    # A progress snapshot is content addressed so later work never overwrites an
    # earlier scientific denominator or turns partial coverage into completion.
    _write_once(out/f"summary_{content_hash(summary)[:16]}.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    sub = parser.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('select')
    p.add_argument('--round11', required=True, type=Path)
    p.add_argument('--policy-v12', required=True, type=Path)
    for name in ('parent', 'screen', 'pair'):
        p = sub.add_parser(name)
        p.add_argument('--case-id', required=True)
        if name == 'pair':
            p.add_argument('--max-new', type=int, default=20)
    sub.add_parser('summary')
    a = parser.parse_args()
    if a.stage == 'select':
        result = create(a.out.resolve(), a.round11, a.policy_v12)
        print(json.dumps(dict(stage=a.stage, experiment_id=result['id'],
                              cases=len(result['selected'])), ensure_ascii=False))
    elif a.stage == 'parent':
        row = parent(a.out, a.case_id)
        print(json.dumps(dict(stage=a.stage, case_id=a.case_id,
                              reached=row['reached_times']), ensure_ascii=False))
    elif a.stage == 'screen':
        screen(a.out, a.case_id)
        print(json.dumps(dict(stage=a.stage, case_id=a.case_id), ensure_ascii=False))
    elif a.stage == 'pair':
        print(json.dumps(dict(stage=a.stage, case_id=a.case_id,
                              new_certified_suffixes=pair(a.out, a.case_id, a.max_new)),
                         ensure_ascii=False))
    else:
        print(json.dumps(summarize(a.out), ensure_ascii=False))


if __name__ == '__main__':
    main()
