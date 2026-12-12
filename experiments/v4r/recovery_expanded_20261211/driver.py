"""Separately identified V4R recovery expansion on archived *training* cases.

This runner never trains a network, selects a checkpoint, or opens the frozen
development/test cohorts. Every expensive suffix is an explicit ``pair`` call.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT))

from experiments.v4r.recovery_expanded_20261211.record_integrity import (
    Timeline, check_case_files, check_snapshots, number)

from target_rl import config
from target_rl.plan_identity import (content_hash, dependency_manifest, file_manifest,
                                     file_sha256, json_value, runtime_versions, source_identity)
from target_rl.v4r.paired_evidence import strict_json, validate_manifest
from target_rl.v4r.paired_identity import verify_collection_index
from target_rl.v4r.policy_control import verify_policy
from target_rl.v4r.reachability import necessary_reachability_margins
from target_rl.v4r.recovery_branch import (collect_parent_snapshots, paired_suffix,
                                           run_suffix, screen_nominal_recovery, verify_branch,
                                           candidate_in_deployed_box)
from target_rl.v4r.validation import validate_outcome

CONFIG = 'configs/v4r_decision_restart_s23.yaml'
FROZEN_SOURCE = '28b6f936a2d9f42debf56e15c57ea53a8ec78c5b'
V12_POLICY = '11d5ba75d75fe7c3f28e1106aec325463bb3909afe6912b963c452f780439167'
R11_ACTOR = '676ac02ee759665f4fad050bb35a95e3d932947044aeb93bb463b6b4381a99e7'
R11_INDEX_FILE = '7a3de2e217350bf3ae05007281eaaea9b241a13ead7c0f28a00386a23517f6fb'
R11_MANIFEST_FILE = 'f5602c2aa9dcd459fd778a3056d77408543f22070cf91a86bdc100ca6428d541'
TIMES = (48, 384, 576)
MAX_CANDIDATES = 6
FROZEN_PILOT_MANIFEST_SHA256 = 'e1bf9e6a5c961d8c225a3edebe972d914dc005eac09d887124721de2b3b10769'
FROZEN_SELECTION_SHA256 = '2588150d82324eec598d94efe4608d0a2d4ef15e30cf2391a5e19b2087f8612b'
FROZEN_SELECTED_CASES = (
    'ld_80010_M', 'ld_80028_M', 'ld_80041_F', 'ld_80066_F',
    'ld_80082_F', 'ld_80087_M', 'ld_80144_F', 'ld_80159_F',
    'ld_80161_M', 'ld_80163_M', 'ld_80176_F', 'ld_80176_M',
    'ld_80213_F', 'ld_80215_M', 'ld_80220_M', 'ld_80233_F',
    'ld_80268_M', 'ld_80276_M', 'ld_80277_F', 'ld_80328_M',
    'ld_80352_F', 'ld_80355_F', 'ld_80365_F', 'ld_80373_M',
)
INITIAL_CERTIFIED_SUFFIX_BUDGET = len(FROZEN_SELECTED_CASES)*len(TIMES)*(MAX_CANDIDATES+1)
MIN_FREE_BYTES = 3*1024**3
FLIGHT_HEADROOM_BYTES = 512*1024**2
CODE_PATHS = ('experiments/v4r/recovery_expanded_20261211',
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


def _ensure_output_space(out):
    free = shutil.disk_usage(out).free
    if free < MIN_FREE_BYTES+FLIGHT_HEADROOM_BYTES:
        raise OSError(f'Insufficient free disk before certified flight: {free} bytes')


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
            or index.get('actor', {}).get('policy_sha256') != R11_ACTOR
            or file_sha256(index_path) != R11_INDEX_FILE
            or file_sha256(source_path) != R11_MANIFEST_FILE
            or len(index['flights']) != 800 or len(source['cases']) != 800):
        raise ValueError('Input is not the frozen complete R11 training collection')
    if verify_collection_index(index, archive, 'collect') != 'BOUND_AT_OPENING':
        raise ValueError('R11 collection opening identity did not verify')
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
    if (tuple(row['case']['case_id'] for row in chosen) != FROZEN_SELECTED_CASES
            or content_hash(chosen) != FROZEN_SELECTION_SHA256):
        raise ValueError('R11 selection differs from the frozen 24-case pilot cohort')
    manifest = dict(schema='v4r-recovery-expanded/1', stage='SELECTION_ONLY',
                    **_identity(cfg),
                    archive=dict(index_sha256=file_sha256(index_path),
                                 manifest_sha256=file_sha256(source_path),
                                 frozen_source_commit=FROZEN_SOURCE),
                    parent_policy=dict(content_sha256=policy['sha256'],
                                       file_sha256=file_sha256(model_path),
                                       path=str(model_path.resolve())),
                    selected=chosen, times=list(TIMES),
                    max_candidates_per_state=MAX_CANDIDATES,
                    certified_suffix_budget=INITIAL_CERTIFIED_SUFFIX_BUDGET,
                    pilot_reference_manifest_sha256=FROZEN_PILOT_MANIFEST_SHA256,
                    selection_sha256=FROZEN_SELECTION_SHA256,
                    final_test_opened=False)
    manifest['id'] = content_hash(manifest)
    _write_once(out/'manifest.json', manifest)
    return manifest


def _open(out):
    out = Path(out)
    manifest = _read(out/'manifest.json')
    if manifest.get('schema') != 'v4r-recovery-expanded/1' or manifest.get('id') != \
            content_hash({k: v for k, v in manifest.items() if k != 'id'}):
        raise ValueError('Pilot manifest content identity mismatch')
    if (tuple(row['case']['case_id'] for row in manifest['selected']) != FROZEN_SELECTED_CASES
            or manifest.get('times') != list(TIMES)
            or manifest.get('max_candidates_per_state') != MAX_CANDIDATES
            or manifest.get('certified_suffix_budget') != INITIAL_CERTIFIED_SUFFIX_BUDGET
            or manifest.get('pilot_reference_manifest_sha256') != FROZEN_PILOT_MANIFEST_SHA256
            or manifest.get('selection_sha256') != FROZEN_SELECTION_SHA256
            or content_hash(manifest['selected']) != FROZEN_SELECTION_SHA256):
        raise ValueError('Expanded recovery cohort or budget differs from the frozen protocol')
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


def _margin(t, x, s0, case, cfg):
    altitude = float(x[0])
    floor = float(cfg['mission']['limits']['altitude_m'][0])
    if altitude < floor:
        return dict(t_s=float(t), status='OUTSIDE_ALTITUDE_DOMAIN',
                    altitude_m=altitude, configured_floor_m=floor,
                    speed_mps=float(x[1]), range_km=(float(x[3])-float(s0))/1000.,
                    range_margin_km=None, speed_margin_mps=None,
                    necessary_conditions_hold=None)
    return dict(t_s=float(t), status='EVALUATED', **asdict(necessary_reachability_margins(
        t_s=float(t), altitude_m=float(x[0]), speed_mps=float(x[1]),
        range_km=(float(x[3])-float(s0))/1000.,
        target_range_km=case['target']['range_km'],
        target_speed_mps=case['target']['speed_mps'], config=cfg)))


def _parent_energy_trace(evidence, case, cfg, experiment_id):
    """Read the already recorded 3 s certified states; do not rerun physics."""
    trace = []
    with gzip.open(evidence, 'rt', encoding='utf-8') as stream:
        header = strict_json(next(stream))
        initial = header['initial_state']
        if (header['kind'] != 'header' or
                header['metadata']['experiment_id'] != experiment_id or
                initial['target'] != case['target']):
            raise ValueError('Parent evidence header differs from frozen case')
        s0 = initial['attributes']['s0']
        previous_t = None
        final_before_x = None
        for line in stream:
            record = strict_json(line)
            if record['kind'] != 'decision':
                continue
            before = record['before']
            t = float(before['t'])
            if previous_t is not None and abs(t-previous_t) > 1e-8:
                raise ValueError('Parent decision evidence has a timeline gap')
            trace.append(_margin(t, before['x'], s0, case, cfg))
            previous_t = float(record['t_end'])
            final_x = record['x_end']
            final_before_x = before['x']
        if previous_t is None:
            raise ValueError('Parent evidence has no certified decision')
        if previous_t > trace[-1]['t_s']:
            trace.append(_margin(previous_t, final_x, s0, case, cfg))
        elif previous_t != trace[-1]['t_s'] or final_x != final_before_x:
            raise ValueError('Parent terminal decision has an inconsistent zero-duration state')
    for prior, current in zip(trace, trace[1:]):
        if current['t_s'] <= prior['t_s']:
            raise ValueError('Parent energy trace times are not increasing')
    first_range = next((row['t_s'] for row in trace if row['range_margin_km'] is not None
                        and row['range_margin_km'] < 0), None)
    first_speed = next((row['t_s'] for row in trace if row['speed_margin_mps'] is not None
                        and row['speed_margin_mps'] < 0), None)
    return dict(schema='v4r-parent-reachability/1', experiment_id=experiment_id,
                case_id=case['case_id'], source_evidence_sha256=file_sha256(evidence),
                assumptions='optimistic necessary conditions; negative excludes a hit from that state',
                sample_period_s=3, states=trace,
                first_recorded_negative_range_s=first_range,
                first_recorded_negative_speed_s=first_speed)


def _check_parent(row, case, manifest, policy, folder):
    if (row.get('experiment_id') != manifest['id'] or row.get('case_id') != case['case_id']
            or row.get('id') != content_hash({k: v for k, v in row.items() if k != 'id'})
            or row.get('requested_times') != list(TIMES)):
        raise ValueError('Parent result identity differs from frozen pilot')
    validate_outcome(row['parent'], context='recovery parent cache')
    evidence = folder/'parent_steps.jsonl.gz'
    energy_path = folder/'parent_reachability.json'
    if (file_sha256(evidence) != row['evidence_sha256'] or
            file_sha256(energy_path) != row['reachability_sha256']):
        raise ValueError('Parent evidence or reachability trace bytes changed')
    timeline = _check_evidence_outcome(
        evidence, row['parent'], dict(experiment_id=manifest['id'], case_id=case['case_id'],
                                      policy_sha256=policy['sha256'], branch='parent'))
    energy = _read(energy_path)
    if (energy['experiment_id'] != manifest['id'] or energy['case_id'] != case['case_id']
            or energy['source_evidence_sha256'] != row['evidence_sha256']):
        raise ValueError('Parent reachability trace identity mismatch')
    check_snapshots(row, TIMES, timeline.starts)
    recorded = {str(int(r['t_s'])): r for r in energy['states'] if r['t_s'] in TIMES}
    if row['checkpoint_reachability'] != {t: recorded[t] for t in row['snapshots']}:
        raise ValueError('Parent checkpoint records disagree with reachability trace')
    for state in row['snapshots'].values():
        verify_branch(state, policy, manifest['id'])
    return row


def parent(out, case_id):
    out, manifest, policy = _open(out)
    selected = {row['case']['case_id']: row for row in manifest['selected']}
    if case_id not in selected:
        raise ValueError('Case was not frozen in pilot selection')
    folder = out/'cases'/case_id
    destination = folder/'parent.json'
    if destination.exists():
        return _check_parent(_read(destination), selected[case_id]['case'], manifest,
                             policy, folder)
    evidence = folder/'parent_steps.jsonl.gz'
    if evidence.exists():
        raise FileExistsError(f'Unresolved parent attempt; inspect before rerun: {evidence}')
    _ensure_output_space(out)
    row = collect_parent_snapshots(selected[case_id]['case'], policy, manifest['id'], TIMES,
                                   evidence_path=evidence)
    energy = _parent_energy_trace(evidence, selected[case_id]['case'],
                                  manifest['resolved_config'], manifest['id'])
    energy_path = folder/'parent_reachability.json'
    _write_once(energy_path, energy)
    row['experiment_id'] = manifest['id']
    row['historical_category'] = selected[case_id]['historical_category']
    row['historical_hit'] = selected[case_id]['historical_hit']
    row['evidence_sha256'] = file_sha256(evidence)
    row['reachability_sha256'] = file_sha256(energy_path)
    row['checkpoint_reachability'] = {
        t: next(item for item in energy['states'] if item['t_s'] == int(t))
        for t in row['snapshots']}
    row['id'] = content_hash(row)
    _write_once(destination, row)
    return row


def screen(out, case_id):
    out, manifest, policy = _open(out)
    selected = {row['case']['case_id']: row for row in manifest['selected']}
    if case_id not in selected:
        raise ValueError('Case was not frozen in pilot selection')
    folder = out/'cases'/case_id
    row = _check_parent(_read(folder/'parent.json'), selected[case_id]['case'],
                        manifest, policy, folder)
    for t, state in sorted(row['snapshots'].items(), key=lambda pair: int(pair[0])):
        destination = folder/f'screen_{t}.json'
        if destination.exists():
            _check_screen(_read(destination), state, policy, manifest)
        else:
            _write_once(destination, screen_nominal_recovery(state, policy, manifest['id']))


def _check_screen(row, state, policy, manifest):
    if (row.get('schema') != 'v4r-nominal-recovery-screen/1'
            or row.get('experiment_id') != manifest['id']
            or row.get('state_id') != state['id']
            or row.get('snapshot_hash') != state['snapshot_hash']
            or row.get('parent_policy_sha256') != policy['sha256']
            or row.get('certified') is not False
            or row.get('id') != content_hash({k: v for k, v in row.items() if k != 'id'})):
        raise ValueError('Nominal screen identity mismatch')
    candidates = row.get('candidate_plans')
    if not isinstance(candidates, list) or len(candidates) > MAX_CANDIDATES or \
            row.get('candidate_plan') != (candidates[0] if candidates else None):
        raise ValueError('Nominal screen candidate list changed')
    feasible = sorted((item for item in row['screening']['tested']
                       if 'terminal_score' in item and item['complete'] and item['feasible']),
                      key=lambda item: (item['terminal_score'], item['name']))
    feasible_plans = [item['plan'] for item in feasible[:MAX_CANDIDATES]]
    if candidates != feasible_plans:
        raise ValueError('Nominal screen no longer has the frozen top-ranked candidates')
    for candidate in candidates:
        candidate_in_deployed_box(state, policy, candidate)
        if candidate not in feasible_plans:
            raise ValueError('Screen candidate was not complete and feasible')
    return row


def _with_evidence_sha(record, path):
    record['evidence_sha256'] = file_sha256(path)
    record['id'] = content_hash({k: v for k, v in record.items() if k != 'id'})
    return record


def _check_evidence_outcome(evidence, result, expected_metadata, *, snapshot=None):
    """Bind the JSON result to the recorded certified flight, not only its bytes."""
    with gzip.open(evidence, 'rt', encoding='utf-8') as stream:
        header = strict_json(next(stream))
        timeline = Timeline.from_header(header, 0 if snapshot is None else snapshot['attributes']['t'],
                                        snapshot)
        outcome = None
        for line in stream:
            item = strict_json(line)
            if item.get('kind') == 'outcome':
                if outcome is not None:
                    raise ValueError('Certified evidence has repeated outcomes')
                outcome = item
            elif outcome is not None:
                raise ValueError('Certified evidence has records after its outcome')
            else:
                timeline.observe(item)
    if (header.get('kind') != 'header' or header.get('metadata') != expected_metadata
            or outcome is None or outcome.get('kind') != 'outcome'):
        raise ValueError('Certified evidence header or terminal outcome mismatch')
    timeline.finish(result['t_end'], outcome)
    required = ('G', 'hit', 't_end', 'reason', 'failure_category', 'range_km', 'V_end',
                'min_margin', 'dD_km', 'dV_mps', 'evidence_stats')
    if any(key not in result or key not in outcome for key in required):
        raise ValueError('Certified JSON or evidence lacks terminal outcome fields')
    for key, value in result.items():
        if key in outcome and outcome[key] != value:
            raise ValueError(f'Certified JSON and recorded outcome disagree: {key}')
    return timeline


def _check_baseline(row, state, policy, manifest, evidence):
    if (row.get('experiment_id') != manifest['id'] or row.get('state_id') != state['id']
            or row.get('snapshot_hash') != state['snapshot_hash']
            or row.get('policy_sha256') != policy['sha256']
            or row.get('candidate') is not None
            or row.get('id') != content_hash({k: v for k, v in row.items() if k != 'id'})
            or row.get('evidence_sha256') != file_sha256(evidence)):
        raise ValueError('Cached certified baseline identity or evidence mismatch')
    validate_outcome(row['result'], context='recovery cached baseline')
    _check_evidence_outcome(evidence, row['result'],
                            dict(experiment_id=manifest['id'],
                                 parent_policy_sha256=policy['sha256'],
                                 snapshot_hash=state['snapshot_hash'], branch='baseline'),
                            snapshot=state['flight'])
    return row


def _check_pair(row, state, policy, manifest, candidate, baseline, evidence):
    trial = row.get('trial', {})
    if (row.get('schema') != 'v4r-recovery-pair/1'
            or row.get('experiment_id') != manifest['id']
            or row.get('state_id') != state['id']
            or row.get('snapshot_hash') != state['snapshot_hash']
            or row.get('parent_policy_sha256') != policy['sha256']
            or row.get('candidate_plan') != candidate
            or row.get('id') != content_hash({k: v for k, v in row.items() if k != 'id'})
            or trial.get('id') != content_hash({k: v for k, v in trial.items() if k != 'id'})
            or trial.get('experiment_id') != manifest['id']
            or trial.get('state_id') != state['id']
            or trial.get('policy_sha256') != policy['sha256']
            or trial.get('snapshot_hash') != state['snapshot_hash']
            or trial.get('candidate') != candidate
            or not trial.get('plans')
            or trial['plans'][0].get('parameters') != candidate
            or trial['plans'][0].get('t') != state['flight']['attributes']['t']
            or trial['plans'][0].get('source') != 'candidate_once'
            or trial.get('evidence_sha256') != file_sha256(evidence)
            or row.get('baseline') != baseline['result']
            or row.get('candidate') != trial.get('result')):
        raise ValueError('Cached certified candidate identity or evidence mismatch')
    validate_outcome(row['candidate'], context='recovery cached candidate')
    _check_evidence_outcome(evidence, row['candidate'],
                            dict(experiment_id=manifest['id'],
                                 parent_policy_sha256=policy['sha256'],
                                 snapshot_hash=state['snapshot_hash'], branch='candidate'),
                            snapshot=state['flight'])
    if (not number(row.get('advantage'))
            or abs(row['advantage']-(row['candidate']['G']-row['baseline']['G'])) > 1e-12
            or row['rescued'] is not (row['candidate']['hit'] and not row['baseline']['hit'])
            or row['lost'] is not (row['baseline']['hit'] and not row['candidate']['hit'])):
        raise ValueError('Cached certified advantage or hit transition mismatch')
    return row


def _global_suffix_count(out):
    root = out/'cases'
    if not root.exists():
        return 0
    attempted = set()
    for path in root.rglob('*'):
        name = path.name
        if name.endswith('_steps.jsonl.gz'):
            stem = name[:-len('_steps.jsonl.gz')]
        elif name.endswith('.json'):
            stem = name[:-len('.json')]
        else:
            continue
        if re.fullmatch(r'(?:baseline_\d+|pair_\d+_\d+)', stem):
            attempted.add((path.parent, stem))
    return len(attempted)


def pair(out, case_id, max_new):
    """Explicitly budget certified suffixes; existing results never rerun."""
    out = Path(out)
    lock = out/'.certified_suffix_lock'
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(f'Pilot suffix runner already active or needs review: {lock}') from exc
    try:
        return _pair_locked(out, case_id, max_new)
    finally:
        lock.rmdir()


def _pair_locked(out, case_id, max_new):
    out, manifest, policy = _open(out)
    if max_new < 1:
        raise ValueError('max_new must be positive')
    selected = {row['case']['case_id']: row for row in manifest['selected']}
    if case_id not in selected:
        raise ValueError('Case was not frozen in pilot selection')
    folder = out/'cases'/case_id
    parent_row = _check_parent(_read(folder/'parent.json'), selected[case_id]['case'],
                               manifest, policy, folder)
    executed = 0
    remaining = manifest['certified_suffix_budget']-_global_suffix_count(out)
    if remaining < 0:
        raise ValueError('Certified suffix budget already exceeded')
    max_new = min(max_new, remaining)
    for t, state in sorted(parent_row['snapshots'].items(), key=lambda pair: int(pair[0])):
        screen_row = _check_screen(_read(folder/f'screen_{t}.json'), state, policy, manifest)
        base_file = folder/f'baseline_{t}.json'
        base_evidence = folder/f'baseline_{t}_steps.jsonl.gz'
        if not base_file.exists():
            if executed >= max_new:
                break
            if base_evidence.exists():
                raise FileExistsError(f'Unresolved baseline attempt: {base_evidence}')
            _ensure_output_space(out)
            result = run_suffix(state, policy, manifest['id'], evidence_path=base_evidence)
            _write_once(base_file, _with_evidence_sha(result, base_evidence))
            executed += 1
        baseline = _check_baseline(_read(base_file), state, policy, manifest, base_evidence)
        for i, candidate in enumerate(screen_row['candidate_plans'][:MAX_CANDIDATES]):
            destination = folder/f'pair_{t}_{i:02d}.json'
            evidence = folder/f'pair_{t}_{i:02d}_steps.jsonl.gz'
            if destination.exists():
                _check_pair(_read(destination), state, policy, manifest, candidate,
                            baseline, evidence)
                continue
            if executed >= max_new:
                return executed
            if evidence.exists():
                raise FileExistsError(f'Unresolved candidate attempt: {evidence}')
            _ensure_output_space(out)
            result = paired_suffix(state, policy, manifest['id'], candidate,
                                   baseline=baseline, evidence_path=evidence)
            _with_evidence_sha(result['trial'], evidence)
            result['id'] = content_hash({k: v for k, v in result.items() if k != 'id'})
            _write_once(destination, result)
            executed += 1
    return executed


def summarize(out):
    out, manifest, policy = _open(out)
    for prior in out.glob('summary_*.json'):
        value = _read(prior)
        if (value.get('schema') not in ('v4r-recovery-expanded-summary/1', 'v4r-recovery-expanded-summary/2')
                or value.get('experiment_id') != manifest['id']
                or prior.name != f"summary_{content_hash(value)[:16]}.json"):
            raise ValueError(f'Prior pilot summary identity mismatch: {prior}')
    pairs, baseline_count, reached, parent_count, screens, expected_pairs = [], 0, 0, 0, 0, 0
    baseline_violations = 0
    violation_cases = set()
    cases_root = out/'cases'
    selected_ids = {r['case']['case_id'] for r in manifest['selected']}
    if cases_root.exists() and any(not p.is_dir() or p.name not in selected_ids
                                   for p in cases_root.iterdir()):
        raise ValueError('Unexpected file or unselected case directory')
    per_case = []
    parent_wall, baseline_wall, candidate_wall = 0., 0., 0.
    for selected in manifest['selected']:
        case = selected['case']
        case_id = case['case_id']
        stratum = case_id.rsplit('_', 1)[1]
        folder = out/'cases'/case_id
        parent_file = folder/'parent.json'
        if not parent_file.exists():
            check_case_files(folder, {})
            per_case.append(dict(case_id=case_id, stratum=stratum,
                                 historical_hit=selected['historical_hit'],
                                 stage='PARENT_NOT_RUN', pairs=0))
            continue
        parent_count += 1
        row = _check_parent(_read(parent_file), case, manifest, policy, folder)
        parent_wall += row['parent']['wall_s']
        reached += len(row['snapshots'])
        case_pairs = []
        registered = {}
        case_baselines = 0
        fixed_first = None
        for t, state in row['snapshots'].items():
            base_file = folder/f'baseline_{t}.json'
            baseline = None
            if base_file.exists():
                baseline = _check_baseline(_read(base_file), state, policy, manifest,
                                           folder/f'baseline_{t}_steps.jsonl.gz')
                baseline_count += 1
                case_baselines += 1
                if baseline['result']['failure_category'] == 'PHYSICAL_CONSTRAINT_VIOLATION':
                    violation_cases.add(case_id)
                    baseline_violations += 1
                baseline_wall += baseline['result']['wall_s']
                if any(baseline['result'][key] != row['parent'][key]
                       for key in ('G', 'hit', 't_end', 'range_km', 'V_end',
                                   'reason', 'failure_category', 'n_switches')):
                    raise ValueError(f'Restored {t} s baseline differs from complete parent flight')
            screen_file = folder/f'screen_{t}.json'
            if not screen_file.exists():
                continue
            screens += 1
            screened = _check_screen(_read(screen_file), state, policy, manifest)
            registered[t] = len(screened['candidate_plans'][:MAX_CANDIDATES])
            expected_pairs += registered[t]
            for i, candidate in enumerate(screened['candidate_plans'][:MAX_CANDIDATES]):
                path = folder/f'pair_{t}_{i:02d}.json'
                if path.exists():
                    if baseline is None:
                        raise ValueError('Candidate exists without a verified baseline')
                    pair_row = _check_pair(_read(path), state, policy, manifest,
                                           candidate, baseline,
                                           folder/f'pair_{t}_{i:02d}_steps.jsonl.gz')
                    pairs.append(pair_row)
                    case_pairs.append(dict(time_s=int(t), rank=i, result=pair_row))
                    candidate_wall += pair_row['candidate']['wall_s']
                    if t == '48' and i == 0:
                        fixed_first = pair_row
        check_case_files(folder, registered)
        case_complete = (len(registered) == case_baselines == len(row['snapshots'])
                         and len(case_pairs) == sum(registered.values()))
        per_case.append(dict(case_id=case_id, stratum=stratum,
                             historical_hit=selected['historical_hit'],
                             parent_hit=row['parent']['hit'],
                             parent_G=row['parent']['G'],
                             parent_category=row['parent']['failure_category'],
                             reached_times=row['reached_times'],
                             checkpoint_reachability=row['checkpoint_reachability'],
                             pairs=len(case_pairs),
                             rescued_pairs=sum(item['result']['rescued'] for item in case_pairs),
                             lost_pairs=sum(item['result']['lost'] for item in case_pairs),
                             any_rescue=any(item['result']['rescued'] for item in case_pairs),
                             any_loss=any(item['result']['lost'] for item in case_pairs),
                             best_observed_advantage=(max(item['result']['advantage']
                                                         for item in case_pairs) if case_pairs else None),
                             fixed_rank0_at_48=(dict(candidate_hit=fixed_first['candidate']['hit'],
                                                     candidate_G=fixed_first['candidate']['G'],
                                                     advantage=fixed_first['advantage'],
                                                     failure_category=fixed_first['candidate']['failure_category'])
                                                if fixed_first is not None else None),
                             completed_baselines=case_baselines,
                             expected_candidate_suffixes=sum(registered.values()),
                             no_candidate_states=sum(n == 0 for n in registered.values()),
                             stage='EXPANDED_PAIRS_RECORDED' if case_complete else 'PARTIAL_DIAGNOSTIC'))
    by_stratum = {}
    for stratum in 'FM':
        cohort = [row for row in per_case if row['stratum'] == stratum]
        done = [row for row in cohort if 'parent_hit' in row]
        by_stratum[stratum] = dict(selected_cases=len(cohort), parent_cases=len(done),
                                  historical_failures=sum(not row['historical_hit'] for row in cohort),
                                  current_parent_failures=sum(not row['parent_hit'] for row in done),
                                  paired_cases=sum(row['pairs'] > 0 for row in done),
                                  distinct_rescued_cases=sum(row['any_rescue'] for row in done),
                                  distinct_harmed_cases=sum(row['any_loss'] for row in done),
                                  rescued_pairs=sum(row['rescued_pairs'] for row in done),
                                  lost_pairs=sum(row['lost_pairs'] for row in done))
    fixed = [row for row in per_case if row.get('fixed_rank0_at_48') is not None]
    finite_margins = [(pair['candidate'].get('min_margin'), pair['baseline'].get('min_margin'))
                      for pair in pairs]
    finite_margins = [(float(a), float(b)) for a, b in finite_margins
                      if type(a) in (int, float) and type(b) in (int, float)
                      and math.isfinite(a) and math.isfinite(b)]
    summary = dict(schema='v4r-recovery-expanded-summary/2', experiment_id=manifest['id'],
                   selected_cases=len(manifest['selected']), parent_cases=parent_count,
                   reached_states=reached, completed_screens=screens,
                   completed_baselines=baseline_count, expected_candidate_suffixes=expected_pairs,
                   completed_candidate_suffixes=len(pairs),
                   initial_certified_suffix_budget=manifest['certified_suffix_budget'],
                   certified_suffixes_used=_global_suffix_count(out),
                   rescued_pairs=sum(row['rescued'] for row in pairs),
                   lost_pairs=sum(row['lost'] for row in pairs),
                   distinct_rescued_cases=sum(row.get('any_rescue', False) for row in per_case),
                   distinct_harmed_cases=sum(row.get('any_loss', False) for row in per_case),
                   by_stratum=by_stratum, per_case=per_case,
                   paired_return=dict(mean_delta_G=(sum(row['advantage'] for row in pairs)/len(pairs)
                                                    if pairs else None),
                                      positive_pairs=sum(row['advantage'] > 0 for row in pairs),
                                      negative_pairs=sum(row['advantage'] < 0 for row in pairs),
                                      zero_pairs=sum(row['advantage'] == 0 for row in pairs)),
                   safety=dict(candidate_physical_violations=sum(
                                   row['candidate']['failure_category'] == 'PHYSICAL_CONSTRAINT_VIOLATION'
                                   for row in pairs),
                               baseline_physical_violations=baseline_violations,
                               baseline_cases_with_physical_violation=len(violation_cases),
                               pairs_with_baseline_physical_violation=sum(
                                   row['baseline']['failure_category'] == 'PHYSICAL_CONSTRAINT_VIOLATION'
                                   for row in pairs),
                               finite_min_margin_pairs=len(finite_margins),
                               mean_delta_min_margin=(sum(a-b for a,b in finite_margins)/len(finite_margins)
                                                      if finite_margins else None)),
                   wall_seconds_summed=dict(parent_full=parent_wall,
                                            baseline_suffix=baseline_wall,
                                            candidate_suffix=candidate_wall,
                                            all=parent_wall+baseline_wall+candidate_wall),
                   fixed_rank0_at_48=dict(evaluated_cases=len(fixed),
                                           rescued_cases=sum(row['fixed_rank0_at_48']['candidate_hit']
                                                             and not row['parent_hit'] for row in fixed),
                                           lost_cases=sum(row['parent_hit'] and not
                                                          row['fixed_rank0_at_48']['candidate_hit'] for row in fixed),
                                           mean_delta_G=(sum(row['fixed_rank0_at_48']['advantage']
                                                             for row in fixed)/len(fixed) if fixed else None)),
                   candidate_failure_categories=dict(Counter(row['candidate']['failure_category']
                                                             for row in pairs)),
                   stage='EXPANDED_PAIRS_RECORDED' if per_case and all(
                       row['stage'] == 'EXPANDED_PAIRS_RECORDED' for row in per_case)
                         else 'INCOMPLETE_DIAGNOSTIC',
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
