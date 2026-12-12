"""Independent certified restart check inside a naturally occurring 8 s morph.

This is a state-restoration control, not a recovery action or policy evaluation.
The frozen v12 policy reaches an active transition at t=87 s in ld_80041_F.
Parent and restored suffix must be run in separate processes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

from target_rl import config
from target_rl.plan_evidence import (close_evidence, flight_result, restore_flight,
                                     snapshot_flight)
from target_rl.plan_identity import (content_hash, dependency_manifest, file_manifest,
                                     file_sha256, json_value, runtime_versions,
                                     snapshot_hash, source_identity)
from target_rl.v4r.flights import new_flight
from target_rl.v4r.paired_evidence import strict_json
from target_rl.v4r.policy_control import PolicyController, verify_policy
from target_rl.v4r.validation import validate_outcome

CONFIG = 'configs/v4r_decision_restart_s23.yaml'
PILOT_MANIFEST_SHA256 = 'e1bf9e6a5c961d8c225a3edebe972d914dc005eac09d887124721de2b3b10769'
V12_POLICY_SHA256 = '11d5ba75d75fe7c3f28e1106aec325463bb3909afe6912b963c452f780439167'
CASE_ID = 'ld_80041_F'
SNAPSHOT_TIME_S = 87.0
EXPECTED_TRANSITION = dict(source=2005, target=2014, started=84.0, duration=8.0)
SCHEMA = 'v4r-transition-replay-control/2'
DECISION_KEYS = ('before', 't_end', 'x_end', 'status_reason')
EXECUTION_KEYS = ('chosen_action', 'pool_key', 'truth_rollout', 'reward', 'done')
VOLATILE_OUTCOME_KEYS = {'kind', 'evidence_path', 'evidence_stats'}
TERMINAL_KEYS = ('G', 'hit', 'reason', 't_end', 'feasible', 'range_km',
                 'V_end', 'h_end', 'dD_km', 'dV_mps', 'failure_category',
                 'physical_violation', 'total_failure', 'n_switches',
                 'channels', 'min_margin', 'evidence_stats', 'exception')


def _read(path):
    return strict_json(Path(path).read_text(encoding='utf-8'))


def _write_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(json_value(value), ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != body:
            raise FileExistsError(f'Existing result differs: {path}')
        return False
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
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


def _bound_config():
    given = os.environ.get('TARGET_RL_CONFIG')
    if given is not None and Path(given).as_posix() != CONFIG:
        raise ValueError(f'TARGET_RL_CONFIG must be {CONFIG}')
    os.environ['TARGET_RL_CONFIG'] = CONFIG
    cfg = config.load()
    if (cfg['mission']['duration_s'] != 1200 or
            cfg['chain']['true_ocp_fallback'] is not True):
        raise ValueError('Transition replay requires the unchanged certified mission')
    return cfg


def _identity(cfg):
    source = source_identity(ROOT)
    if not source['source_clean']:
        raise ValueError('Commit and clean the standalone control source first')
    return dict(source=source, resolved_config=cfg,
                config_sha256=content_hash(cfg),
                physical_dependencies=dependency_manifest(cfg, ROOT, active_only=True),
                runtime=runtime_versions(),
                control_code=file_manifest(ROOT,
                    ('experiments/v4r/transition_replay_20261211',)))


def _pilot_and_policy(pilot_path, policy_path):
    pilot_path, policy_path = Path(pilot_path), Path(policy_path)
    if file_sha256(pilot_path) != PILOT_MANIFEST_SHA256:
        raise ValueError('Pilot selection manifest bytes changed')
    pilot = _read(pilot_path)
    if (pilot.get('schema') != 'v4r-recovery-pilot/1' or
            pilot.get('id') != content_hash({k: v for k, v in pilot.items() if k != 'id'}) or
            pilot.get('parent_policy', {}).get('content_sha256') != V12_POLICY_SHA256):
        raise ValueError('Pilot selection identity changed')
    selected = [row for row in pilot['selected'] if row['case']['case_id'] == CASE_ID]
    if len(selected) != 1:
        raise ValueError('Controlled case is not unique in frozen training selection')
    policy = verify_policy(_read(policy_path))
    if policy['sha256'] != V12_POLICY_SHA256:
        raise ValueError('Policy is not frozen v12')
    return selected[0], policy


def select(out, pilot_path, policy_path):
    out = Path(out).resolve()
    if out.is_relative_to(ROOT):
        raise ValueError('Control output must be outside the source worktree')
    cfg = _bound_config()
    selected, policy = _pilot_and_policy(pilot_path, policy_path)
    manifest = dict(schema=SCHEMA, stage='CONTROL_SELECTION_ONLY',
                    **_identity(cfg), selected=selected,
                    case_id=CASE_ID, snapshot_time_s=SNAPSHOT_TIME_S,
                    expected_transition=EXPECTED_TRANSITION,
                    pilot_reference=dict(path=str(Path(pilot_path).resolve()),
                                         sha256=file_sha256(pilot_path)),
                    parent_policy=dict(path=str(Path(policy_path).resolve()),
                                       file_sha256=file_sha256(policy_path),
                                       content_sha256=policy['sha256']),
                    final_test_opened=False,
                    claim='Exact certified transition-state restart only; no candidate or policy gain')
    manifest['id'] = content_hash(manifest)
    _write_once(out / 'manifest.json', manifest)
    return manifest


def _open(out):
    out = Path(out)
    manifest = _read(out / 'manifest.json')
    if (manifest.get('schema') != SCHEMA or
            manifest.get('id') != content_hash({k: v for k, v in manifest.items() if k != 'id'}) or
            manifest.get('case_id') != CASE_ID or
            manifest.get('snapshot_time_s') != SNAPSHOT_TIME_S or
            manifest.get('expected_transition') != EXPECTED_TRANSITION or
            manifest.get('pilot_reference', {}).get('sha256') != PILOT_MANIFEST_SHA256 or
            manifest.get('parent_policy', {}).get('content_sha256') != V12_POLICY_SHA256 or
            manifest.get('final_test_opened') is not False):
        raise ValueError('Transition control manifest identity changed')
    cfg = _bound_config()
    for key, value in _identity(cfg).items():
        if manifest.get(key) != value:
            raise ValueError(f'Frozen control input changed: {key}')
    pilot_path = Path(manifest['pilot_reference']['path'])
    policy_path = Path(manifest['parent_policy']['path'])
    if (file_sha256(pilot_path) != PILOT_MANIFEST_SHA256 or
            file_sha256(policy_path) != manifest['parent_policy']['file_sha256']):
        raise ValueError('Referenced pilot or policy bytes changed')
    selected, policy = _pilot_and_policy(pilot_path, policy_path)
    if selected != manifest['selected']:
        raise ValueError('Frozen training case changed')
    return out, manifest, policy


def _transition(z, t):
    z = dict(z) if isinstance(z, dict) else vars(z).copy()
    active = z['source'] != z['target'] and t < z['started'] + z['duration'] - 1e-10
    return dict(**z, active=active,
                fraction=(min(1.0, max(0.0, (t-z['started']) / z['duration']))
                          if z['source'] != z['target'] else 1.0))


def _controller_memory(controller):
    return dict(u=None if controller.u is None else controller.u.tolist(),
                next_cycle=float(controller.next_cycle),
                cycles=int(controller.cycles),
                inference_wall_s=float(controller.inference_wall_s))


def _restore_controller(env, policy, memory):
    controller = PolicyController(env, policy)
    controller.u = None if memory['u'] is None else np.asarray(memory['u'], float).copy()
    controller.next_cycle = float(memory['next_cycle'])
    controller.cycles = int(memory['cycles'])
    controller.inference_wall_s = float(memory['inference_wall_s'])
    if controller.u is None or controller.next_cycle <= SNAPSHOT_TIME_S:
        raise ValueError('Controlled snapshot must be inside a running 48 s plan')
    return controller


def _seal_failure(env, exc):
    writer = getattr(env, '_evidence', None)
    if writer is not None and not writer.closed:
        writer.close(dict(engineering_failure=dict(type=type(exc).__name__,
                          message=str(exc), traceback=traceback.format_exc())))
        env._evidence = None


def _run_observed_parent(env, controller):
    """Observe the writer at a committed inner step, inside the current decision."""
    captured = None
    writer = env._evidence
    emit = writer.write

    def record(row):
        nonlocal captured
        emit(row)
        if row['kind'] != 'decision' or row['t_end'] != SNAPSHOT_TIME_S:
            return
        if captured is not None or env.t != SNAPSHOT_TIME_S or env.done:
            raise ValueError('Expected one live checkpoint at the committed inner-step endpoint')
        if not start < env.t < end:
            raise ValueError('The specified checkpoint must be inside a held decision')
        captured = dict(flight=snapshot_flight(env, include_evidence=False),
                        controller=_controller_memory(controller),
                        hold=dict(start_s=start, end_s=end, action=int(env.last_action)),
                        transition=_transition(env.chain_state['transition'], env.t))

    writer.write = record
    try:
        while not env.done:
            start = env.t
            end = start + env.w['decision']
            env.step(controller.action(env))
    finally:
        writer.write = emit
    return captured


def _finish_held_decision(env, hold):
    """Resume only the unfinished part of ChainFlight.step; the action was applied already."""
    end = hold['end_s']
    if (env.t != SNAPSHOT_TIME_S or env.done or
            hold['start_s'] != env.t - env.t % env.w['decision'] or
            end != hold['start_s'] + env.w['decision'] or
            not hold['start_s'] < env.t < end or hold['action'] != env.last_action):
        raise ValueError('Inconsistent interrupted decision at the frozen checkpoint')
    level = env.w_cur if env.morph and env.w_cur > 0 else None
    while not env.done and env.t < end - 1e-9:
        before = env.t
        env._chain_step(level)
        if env.t > end or (not env.done and env.t <= before):
            raise ValueError('Restored inner step missed its decision boundary')
    every = config.load()['guidance'].get('predict_every_s', env.w['decision'])
    if not env.done and env.t >= env.last_pred_t + every - 1e-6:
        env._predict()
    if env.done:
        env.info.update(n_predictions=env.npred, n_invalid_predictions=getattr(env, 'n_invalid_pred', 0))


def parent(out):
    out, manifest, policy = _open(out)
    destination, evidence = out / 'parent.json', out / 'parent_steps.jsonl.gz'
    if destination.exists():
        row = _read(destination)
        _check_parent(row, manifest, evidence)
        return row
    if evidence.exists():
        raise FileExistsError(f'Unresolved parent evidence, inspect before retry: {evidence}')
    env = new_flight(manifest['selected']['case'], True, evidence,
                     dict(experiment_id=manifest['id'], case_id=CASE_ID,
                          policy_sha256=policy['sha256'], branch='parent',
                          control='natural-transition-restart'))
    controller = PolicyController(env, policy)
    try:
        started = time.perf_counter()
        captured = _run_observed_parent(env, controller)
        result = flight_result(env, time.perf_counter()-started)
        validate_outcome(result, context='transition control parent')
        close_evidence(env)
    except Exception as exc:
        _seal_failure(env, exc)
        raise
    if captured is None:
        status = 'CHECKPOINT_NOT_REACHED'
    elif not captured['transition']['active'] or any(
            captured['transition'][key] != value for key, value in EXPECTED_TRANSITION.items()):
        status = 'EXPECTED_TRANSITION_NOT_ACTIVE'
    else:
        status = 'ACTIVE_TRANSITION_CAPTURED'
    row = dict(schema='v4r-transition-parent/1', experiment_id=manifest['id'],
               case_id=CASE_ID, snapshot_time_s=SNAPSHOT_TIME_S,
               status=status, capture=captured, parent=result,
               evidence_sha256=file_sha256(evidence))
    if captured is not None:
        row['snapshot_hash'] = snapshot_hash(captured['flight'])
    row['id'] = content_hash(row)
    _write_once(destination, row)
    return row


def _check_parent(row, manifest, evidence):
    if (row.get('schema') != 'v4r-transition-parent/1' or
            row.get('experiment_id') != manifest['id'] or row.get('case_id') != CASE_ID or
            row.get('snapshot_time_s') != SNAPSHOT_TIME_S or
            row.get('id') != content_hash({k: v for k, v in row.items() if k != 'id'}) or
            row.get('evidence_sha256') != file_sha256(evidence)):
        raise ValueError('Controlled parent identity or raw evidence changed')
    validate_outcome(row['parent'], context='controlled parent cache')
    if row['capture'] is not None:
        if row['snapshot_hash'] != snapshot_hash(row['capture']['flight']):
            raise ValueError('Controlled snapshot changed')
        if row['capture']['flight']['attributes']['t'] != SNAPSHOT_TIME_S:
            raise ValueError('Controlled snapshot time changed')
        observed = _transition(row['capture']['flight']['chain_state']['transition'],
                               SNAPSHOT_TIME_S)
        if row['capture']['transition'] != observed:
            raise ValueError('Captured transition disagrees with full flight snapshot')
        expected_active = observed['active'] and all(
            observed[key] == value for key, value in EXPECTED_TRANSITION.items())
        if (row['status'] == 'ACTIVE_TRANSITION_CAPTURED') != expected_active:
            raise ValueError('Controlled transition status disagrees with snapshot')
    elif row['status'] != 'CHECKPOINT_NOT_REACHED':
        raise ValueError('Controlled parent lacks its declared transition snapshot')
    return row


def baseline(out):
    out, manifest, policy = _open(out)
    prior = _check_parent(_read(out / 'parent.json'), manifest, out / 'parent_steps.jsonl.gz')
    if prior['status'] != 'ACTIVE_TRANSITION_CAPTURED':
        raise ValueError(f'No active transition to restore: {prior["status"]}')
    destination, evidence = out / 'baseline.json', out / 'baseline_steps.jsonl.gz'
    if destination.exists():
        row = _read(destination)
        _check_baseline(row, manifest, prior, evidence)
        return row
    if evidence.exists():
        raise FileExistsError(f'Unresolved baseline evidence, inspect before retry: {evidence}')
    captured = prior['capture']
    env = restore_flight(captured['flight'], evidence,
                         dict(experiment_id=manifest['id'], case_id=CASE_ID,
                              parent_policy_sha256=policy['sha256'],
                              snapshot_hash=prior['snapshot_hash'],
                              branch='baseline', control='natural-transition-restart'))
    try:
        controller = _restore_controller(env, policy, captured['controller'])
        started = time.perf_counter()
        _finish_held_decision(env, captured['hold'])
        while not env.done:
            env.step(controller.action(env))
        result = flight_result(env, time.perf_counter()-started)
        validate_outcome(result, context='transition control restored suffix')
        close_evidence(env)
    except Exception as exc:
        _seal_failure(env, exc)
        raise
    row = dict(schema='v4r-transition-baseline/1', experiment_id=manifest['id'],
               case_id=CASE_ID, snapshot_time_s=SNAPSHOT_TIME_S,
               snapshot_hash=prior['snapshot_hash'], result=result,
               evidence_sha256=file_sha256(evidence))
    row['id'] = content_hash(row)
    _write_once(destination, row)
    return row


def _check_baseline(row, manifest, parent_row, evidence):
    if (row.get('schema') != 'v4r-transition-baseline/1' or
            row.get('experiment_id') != manifest['id'] or row.get('case_id') != CASE_ID or
            row.get('snapshot_time_s') != SNAPSHOT_TIME_S or
            row.get('snapshot_hash') != parent_row['snapshot_hash'] or
            row.get('id') != content_hash({k: v for k, v in row.items() if k != 'id'}) or
            row.get('evidence_sha256') != file_sha256(evidence)):
        raise ValueError('Controlled baseline identity or raw evidence changed')
    validate_outcome(row['result'], context='controlled restored suffix cache')
    return row


def _evidence(path):
    header, outcome, decisions = None, None, []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for number, line in enumerate(stream, start=1):
            row = strict_json(line)
            kind = row.get('kind')
            if number == 1:
                if kind != 'header' or row.get('schema') != 'plan-flight-evidence/1':
                    raise ValueError(f'{path}: first row is not a certified header')
                header = row
            elif kind == 'decision':
                if outcome is not None:
                    raise ValueError(f'{path}: decision after outcome')
                decisions.append(row)
            elif kind == 'outcome':
                if outcome is not None:
                    raise ValueError(f'{path}: duplicate outcome')
                outcome = row
            else:
                raise ValueError(f'{path}: unexpected evidence row {kind!r} at {number}')
    if header is None or outcome is None or not decisions:
        raise ValueError(f'{path}: incomplete certified evidence')
    return header, decisions, outcome


def compare_decisions(parent_rows, baseline_rows, t_s, parent_end, baseline_end):
    errors, first = [], None
    if not baseline_rows or baseline_rows[0]['before']['t'] != t_s:
        errors.append('Restored suffix did not begin at the frozen transition state')
    if parent_rows and parent_rows[0]['before']['t'] != 0:
        errors.append('Parent evidence did not begin at mission start')
    for label, rows, end in (('parent', parent_rows, parent_end),
                              ('baseline', baseline_rows, baseline_end)):
        seen = set()
        for i, row in enumerate(rows):
            t, t_end = row['before']['t'], row['t_end']
            if not isinstance(t, (int, float)) or not isinstance(t_end, (int, float)) or t_end < t:
                errors.append(f'{label}: invalid interval at decision {i}')
                continue
            if t in seen:
                errors.append(f'{label}: duplicate decision time {t}')
            seen.add(t)
            if t_end == t and i != len(rows) - 1:
                errors.append(f'{label}: nonterminal zero-length decision at {t}')
        for left, right in zip(rows, rows[1:]):
            if left['t_end'] != right['before']['t']:
                errors.append(f'{label}: timeline gap or overlap after {left["before"]["t"]}')
        if rows and rows[-1]['t_end'] != end:
            errors.append(f'{label}: final decision endpoint differs from terminal time')
    tail = [row for row in parent_rows if row['before']['t'] >= t_s]
    if len(tail) != len(baseline_rows):
        errors.append(f'Decision-count mismatch: parent {len(tail)} vs baseline {len(baseline_rows)}')
    for i, (left, right) in enumerate(zip(tail, baseline_rows)):
        changed = [key for key in DECISION_KEYS if left.get(key) != right.get(key)]
        lex, rex = left.get('execution') or {}, right.get('execution') or {}
        changed.extend('execution.'+key for key in EXECUTION_KEYS
                       if lex.get(key) != rex.get(key))
        if changed:
            if first is None:
                first = dict(index=i, time_s=left['before'].get('t'), fields=changed)
            errors.append(f'Decision {i} at {left["before"].get("t")}: {changed} differ')
    return dict(errors=errors, first_difference=first,
                compared_suffix_decisions=min(len(tail), len(baseline_rows)),
                parent_suffix_decisions=len(tail), baseline_decisions=len(baseline_rows))


def audit(out):
    out, manifest, _ = _open(out)
    prior = _check_parent(_read(out / 'parent.json'), manifest, out / 'parent_steps.jsonl.gz')
    restored = _check_baseline(_read(out / 'baseline.json'), manifest, prior,
                               out / 'baseline_steps.jsonl.gz')
    ph, pd, po = _evidence(out / 'parent_steps.jsonl.gz')
    bh, bd, bo = _evidence(out / 'baseline_steps.jsonl.gz')
    errors = []
    expected_parent = dict(experiment_id=manifest['id'], case_id=CASE_ID,
                           policy_sha256=manifest['parent_policy']['content_sha256'],
                           branch='parent', control='natural-transition-restart')
    expected_baseline = dict(experiment_id=manifest['id'], case_id=CASE_ID,
                             parent_policy_sha256=manifest['parent_policy']['content_sha256'],
                             snapshot_hash=prior['snapshot_hash'], branch='baseline',
                             control='natural-transition-restart')
    if ph.get('metadata') != expected_parent or bh.get('metadata') != expected_baseline:
        errors.append('Certified evidence metadata differs from frozen control')
    if ph.get('initial_state', {}).get('attributes', {}).get('t') != 0:
        errors.append('Parent evidence did not begin at mission start')
    initial = deepcopy(bh.get('initial_state', {}))
    initial.pop('evidence_stats', None)
    initial.pop('exception', None)
    if initial != prior['capture']['flight']:
        errors.append('Restored initial state differs from complete captured flight state')
    transition = prior['capture']['transition']
    if (prior['status'] != 'ACTIVE_TRANSITION_CAPTURED' or
            not transition['active'] or transition['fraction'] != 3.0 / 8.0):
        errors.append('Captured state is not the frozen 3/8 transition')
    for label, result, outcome in (('parent', prior['parent'], po),
                                   ('baseline', restored['result'], bo)):
        for key in TERMINAL_KEYS:
            if key not in outcome or key not in result or outcome[key] != result[key]:
                errors.append(f'{label} JSON differs from terminal gzip outcome: {key}')
    outcome_keys = sorted((set(po) | set(bo)) - VOLATILE_OUTCOME_KEYS)
    for key in outcome_keys:
        if (key in po) != (key in bo) or po.get(key) != bo.get(key):
            errors.append(f'Full-task terminal differs after restart: {key}')
    decision_check = compare_decisions(pd, bd, SNAPSHOT_TIME_S,
                                       prior['parent']['t_end'], restored['result']['t_end'])
    errors.extend(decision_check['errors'])
    report = dict(schema='v4r-transition-replay-audit/1',
                  experiment_id=manifest['id'], case_id=CASE_ID,
                  snapshot_time_s=SNAPSHOT_TIME_S, transition=transition,
                  status='VALID' if not errors else 'INVALID', errors=errors,
                  compared_suffix_decisions=decision_check['compared_suffix_decisions'],
                  parent_suffix_decisions=decision_check['parent_suffix_decisions'],
                  baseline_decisions=decision_check['baseline_decisions'],
                  first_difference=decision_check['first_difference'],
                  parent_outcome=prior['parent'], baseline_outcome=restored['result'],
                  files={name: dict(path=str((out / name).resolve()),
                                    sha256=file_sha256(out / name))
                         for name in ('manifest.json', 'parent.json', 'baseline.json',
                                      'parent_steps.jsonl.gz', 'baseline_steps.jsonl.gz')},
                  interpretation='Certified restart equivalence only; not a recovery gain or test-set result')
    _write_once(out / 'audit.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    sub = parser.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('select')
    p.add_argument('--pilot-manifest', type=Path, required=True)
    p.add_argument('--policy-v12', type=Path, required=True)
    sub.add_parser('parent')
    sub.add_parser('baseline')
    sub.add_parser('audit')
    args = parser.parse_args(argv)
    if args.stage == 'select':
        result = select(args.out, args.pilot_manifest, args.policy_v12)
        print(json.dumps(dict(stage=args.stage, experiment_id=result['id'])))
    elif args.stage == 'parent':
        row = parent(args.out)
        print(json.dumps(dict(stage=args.stage, status=row['status'],
                              transition=(row['capture'] or {}).get('transition'))))
        if row['status'] != 'ACTIVE_TRANSITION_CAPTURED':
            return 2
    elif args.stage == 'baseline':
        row = baseline(args.out)
        print(json.dumps(dict(stage=args.stage, hit=row['result']['hit'])))
    else:
        result = audit(args.out)
        print(json.dumps(dict(stage=args.stage, status=result['status'],
                              compared_suffix_decisions=result['compared_suffix_decisions'],
                              errors=result['errors'])))
        if result['status'] != 'VALID':
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
