"""Read-only checks on the learned-drag driver's paired evaluation records."""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from target_rl.plan_identity import file_sha256
from .validation import InvalidScientificOutcome, validate_outcome


def strict_json(text):
    def invalid(token):
        raise ValueError(f"invalid JSON number {token}")

    def finite_float(token):
        result = float(token)
        if not math.isfinite(result):
            invalid(token)
        return result

    def unique_keys(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"duplicate JSON key {name!r}")
            result[name] = value
        return result

    return json.loads(text, parse_constant=invalid, parse_float=finite_float, object_pairs_hook=unique_keys)


def validate_manifest(cases, methods):
    if not methods or any(not isinstance(m, str) or not m or
                          any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for char in m)
                          or m in ('.', '..') for m in methods):
        raise ValueError("invalid method name")
    if len(set(methods)) != len(methods):
        raise ValueError("duplicate method in manifest")
    by_case = {}
    groups = defaultdict(list)
    for case in cases:
        cid = case['case_id']
        suffix = cid.rsplit('_', 1)[-1]
        if cid in by_case or '/' in cid or '\\' in cid or suffix not in ('F', 'M'):
            raise ValueError(f"invalid or duplicate manifest case {cid!r}")
        target = case['target']
        if not isinstance(target['name'], str) or not target['name'] or any(
                not number(target[key]) for key in ('range_km', 'speed_mps')):
            raise ValueError(f"invalid manifest target for {cid}")
        if case.get('target_id', target['name']) != target['name']:
            raise ValueError(f"manifest target identity mismatch for {cid}")
        strata = {'F': 'sampled_fixed_hull_inside', 'M': 'sampled_fixed_hull_outside'}
        if case.get('stratum', suffix) not in (suffix, strata[suffix]):
            raise ValueError(f"manifest stratum mismatch for {cid}")
        if 'scenario' in case:
            sc = case['scenario']
            if case['scenario_id'] != f"{sc['level']}_{sc['seed']}":
                raise ValueError(f"manifest scenario mismatch for {cid}")
        groups[case['scenario_id']].append(suffix)
        by_case[cid] = case
    if not groups or any(sorted(labels) != ['F', 'M'] for labels in groups.values()):
        raise ValueError("manifest needs exactly one F and one M per scenario")
    return by_case


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def completed(row):
    return row['failure_category'] in ('COMPLETED_HIT', 'COMPLETED_MISS')


def terminal_errors(rows):
    """Keep last-state errors and true fixed-time endpoint errors distinct."""
    finished = [r for r in rows if completed(r)]

    def means(group):
        return dict(cases=len(group),
                    mean_abs_dD_km=(sum(abs(r['dD_km']) for r in group)/len(group) if group else None),
                    mean_abs_dV_mps=(sum(abs(r['dV_mps']) for r in group)/len(group) if group else None))

    return dict(all_recorded_end_states=means(rows), completed_at_mission_time=means(finished))


def paired_completed_errors(left, right):
    """Evaluate both methods on the identical subset reaching the mission time."""
    if set(left) != set(right):
        raise ValueError('Unpaired error comparison')
    ids = sorted(cid for cid in left if completed(left[cid]) and completed(right[cid]))

    def mae(rows, key):
        return sum(abs(rows[cid][key]) for cid in ids)/len(ids) if ids else None

    a, b = ({key: mae(rows, key) for key in ('dD_km', 'dV_mps')} for rows in (left, right))
    return dict(cases=len(ids), left_mean_abs_dD_km=a['dD_km'], right_mean_abs_dD_km=b['dD_km'],
                left_mean_abs_dV_mps=a['dV_mps'], right_mean_abs_dV_mps=b['dV_mps'],
                left_minus_right_abs_dD_km=(a['dD_km']-b['dD_km'] if ids else None),
                left_minus_right_abs_dV_mps=(a['dV_mps']-b['dV_mps'] if ids else None))


def validate_paired_config(cfg):
    """Read the fixed-duration outcome contract before checking any records."""
    mission, limits, reward = (cfg[key] for key in ('mission', 'hit', 'reward'))
    if mission.get('end', 'time') != 'time':
        raise ValueError("paired evidence requires a fixed-duration mission")
    shape = reward.get('shape')
    if shape not in (None, 'log_tol'):
        raise ValueError("unsupported paired reward shape")
    duration = mission['duration_s']
    positive = [duration, limits['range_km'], limits['speed_mps']]
    if shape is None:
        positive.extend([reward['range_scale_km'], reward['speed_scale_mps']])
    if any(not number(v) or v <= 0 for v in positive):
        raise ValueError("mission duration, hit tolerances and reward scales must be positive and finite")
    if not number(reward['miss_cap']) or reward['miss_cap'] < 0:
        raise ValueError("miss cap must be nonnegative and finite")
    values = (reward['hit_bonus'], reward['violation'])
    if not all(number(v) for v in values):
        raise ValueError("terminal reward constants must be finite")
    return duration, (min(*values, -reward['miss_cap']), max(*values, 0.))


def check_row(row, case, cfg, duration_s, reward_bounds):
    from certified_flight.diagnostics import MARGIN_NAMES
    from target_rl.plan_evidence import classify_failure

    if row.get('scenario_id') != case['scenario_id'] or row.get('stratum') != case['case_id'].rsplit('_', 1)[-1]:
        raise ValueError("scenario or stratum mismatch")
    for name in ('hit', 'feasible', 'physical_violation', 'total_failure'):
        if type(row.get(name)) is not bool:
            raise ValueError(f"{name} must be a boolean")
    stats = row.get('evidence_stats')
    if not isinstance(stats, dict):
        raise ValueError("missing evidence_stats")
    validate_outcome(row, duration_s=duration_s, reward_bounds=reward_bounds)
    for key in ('h_end', 'min_margin', 'wall_s'):
        if not number(row.get(key)):
            raise ValueError(f"missing or nonfinite {key}")
    if row['wall_s'] < 0 or type(row.get('n_switches')) is not int or row['n_switches'] < 0:
        raise ValueError("invalid wall time or switch count")
    if not isinstance(row.get('controller'), dict):
        raise ValueError("missing controller record")
    if 'channels' not in row or not isinstance(row['channels'], dict):
        raise ValueError("missing channel counts")
    if any(type(count) is not int or count < 0 for count in row['channels'].values()):
        raise ValueError("invalid channel count")
    for key in ('inference_wall_s', 'optimization_wall_s'):
        if key in row['controller'] and (not number(row['controller'][key]) or row['controller'][key] < 0):
            raise ValueError(f"invalid controller timing {key}")
    for item in ('actual_truth_violation_steps', 'nominal_audit_rejections', 'oracle_attempts'):
        if type(stats.get(item)) is not int or stats[item] < 0:
            raise ValueError(f"invalid evidence count {item}")
    margins = stats.get('minimum_margins')
    committed_steps = stats.get('committed_steps')
    if margins is not None or committed_steps is not None:
        if (not isinstance(margins, dict) or type(committed_steps) is not int or committed_steps < 0
                or stats['actual_truth_violation_steps'] > committed_steps):
            raise ValueError('inconsistent executed-margin evidence counts')
        if (committed_steps > 0) != bool(margins):
            raise ValueError('executed-margin evidence missing or present without execution')
        if committed_steps and set(margins) != set(MARGIN_NAMES):
            raise ValueError('executed constraint margin names differ from the certified plant')
        if any(not number(v) for v in margins.values()):
            raise ValueError('nonfinite executed constraint margin')
        if committed_steps:
            minimum = min(margins.values())
            if not math.isclose(row['min_margin'], minimum, rel_tol=0., abs_tol=1e-7):
                raise ValueError('minimum margin disagrees with executed samples')
            crossed = minimum < -1e-7
            if ((stats['actual_truth_violation_steps'] > 0) != crossed
                    or (row['min_margin'] < -1e-7) != crossed
                    or row['physical_violation'] != crossed):
                raise ValueError('physical violation contradicts executed margins or count')
        elif row['physical_violation']:
            raise ValueError('physical violation without an executed step')
    if 'oracle_solver_calls' in stats:
        calls = stats['oracle_solver_calls']
        if not isinstance(calls, dict) or any(type(v) is not int or v < 0 for v in calls.values()):
            raise ValueError("invalid oracle solver counts")
    for key in ('recording_wall_s', 'wall_s'):
        if key in stats and (not number(stats[key]) or stats[key] < 0):
            raise ValueError(f"invalid evidence timing {key}")
    # Reject nested NaN and Infinity in rows obtained directly from workers too.
    json.dumps(row, allow_nan=False)
    truth = classify_failure(row, stats, row.get('exception'))
    for key in ('failure_category', 'physical_violation', 'total_failure'):
        if row[key] != truth[key]:
            raise ValueError(f"{key} contradicts recorded reason or evidence")
    completed = row['failure_category'] in ('COMPLETED_HIT', 'COMPLETED_MISS')
    if row['feasible'] != completed or (row['reason'] == 'END') != completed:
        raise ValueError("feasibility or terminal reason contradicts failure category")
    target = case['target']
    for end, error, field in [('range_km', 'dD_km', 'range_km'), ('V_end', 'dV_mps', 'speed_mps')]:
        if not math.isclose(row[end] - target[field], row[error], rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"{error} inconsistent with manifest target")
    for key, expected in [('target', target['name']), ('target_range_km', target['range_km']),
                          ('target_speed_mps', target['speed_mps'])]:
        if key in row and row[key] != expected:
            raise ValueError(f"{key} contradicts manifest")
    # Reconstruct directly from endpoints and the separately supplied case target.
    dr = row['range_km'] - target['range_km']
    dv = row['V_end'] - target['speed_mps']
    limits, reward = cfg['hit'], cfg['reward']
    hit = completed and abs(dr) <= limits['range_km'] and abs(dv) <= limits['speed_mps']
    if row['hit'] != hit or (row['failure_category'] == 'COMPLETED_HIT') != hit:
        raise ValueError("hit contradicts terminal status or frozen tolerances")
    if not completed:
        expected = reward['violation']
    elif hit:
        expected = reward['hit_bonus']
    elif reward.get('shape') == 'log_tol':
        z = math.hypot(dr / limits['range_km'], dv / limits['speed_mps'])
        expected = -min(0.5 * math.log2(max(z, 1.0)), reward['miss_cap'])
    else:
        z = math.hypot(dr / reward['range_scale_km'], dv / reward['speed_scale_mps'])
        expected = -min(z, reward['miss_cap'])
    atol = 1e-12 if completed and not hit else 0.
    if not number(row['G']) or not math.isclose(row['G'], expected, rel_tol=0., abs_tol=atol):
        raise ValueError(f"G disagrees with frozen terminal reward: recorded={row['G']}, expected={expected}")


def check_controller(row, identities):
    ctrl = row['controller']
    contract = identities[row['method']]
    if ctrl.get('kind') != contract['kind']:
        raise ValueError("controller kind mismatch")
    for key in ('policy_sha256', 'model_sha256', 'certifier_q_margin'):
        if key in contract and (key not in ctrl or ctrl[key] != contract[key]):
            raise ValueError(f"controller {key} mismatch")


def check_evidence(folder, row, case):
    from certified_flight.diagnostics import MARGIN_NAMES

    root = Path(folder).resolve()
    path = (root / row['method'] / (case['case_id'] + '.jsonl.gz')).resolve()
    if not path.is_relative_to(root) or row.get('evidence_sha256') != file_sha256(path):
        raise ValueError("evidence path or digest mismatch")
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        header = strict_json(stream.readline())
        stats = row['evidence_stats']
        step_keys = ('attempted_steps', 'committed_steps')
        timeline = any(key in stats for key in step_keys)
        attempted = committed = truth_violations = 0
        observed_margins = {}
        if timeline:
            if (any(type(stats.get(key)) is not int or stats[key] < 0 for key in step_keys)
                    or stats['committed_steps'] > stats['attempted_steps']):
                raise ValueError("invalid archive decision counts")
            last_time = header['initial_state']['attributes']['t']
            if not number(last_time):
                raise ValueError("invalid archive start time")
            last_x = header['initial_state']['attributes'].get('x')
            if not isinstance(last_x, list) or len(last_x) != 4 or any(not number(v) for v in last_x):
                raise ValueError('invalid archive initial state')
        footer = None
        refusal_seen = False
        for line in stream:
            if footer is not None:
                raise ValueError("records after evidence outcome")
            record = strict_json(line)
            if record['kind'] == 'outcome':
                footer = record
            elif timeline and record['kind'] == 'decision':
                start, end = record['before']['t'], record['t_end']
                if not number(start) or not number(end) or start != last_time or refusal_seen:
                    raise ValueError("discontinuous archive decision timeline")
                execution = record.get('execution')
                if execution is not None and (not isinstance(execution, dict) or not execution):
                    raise ValueError("invalid execution record in archive decision timeline")
                before_x, after_x = record['before'].get('x'), record.get('x_end')
                if (before_x != last_x or not isinstance(after_x, list) or len(after_x) != 4
                        or any(not number(v) for v in after_x)):
                    raise ValueError('discontinuous archive decision state')
                if execution:
                    if not math.isclose(end-start, 3., rel_tol=0., abs_tol=1e-7):
                        raise ValueError('invalid committed decision duration')
                    rollout = execution.get('truth_rollout')
                    if (not isinstance(rollout, dict) or not isinstance(rollout.get('x'), list)
                            or not rollout['x']):
                        raise ValueError('invalid execution rollout')
                    samples = rollout.get('samples')
                    if (not isinstance(samples, list) or len(samples) < 4
                            or any(not isinstance(stage, list) or not stage or not number(stage[0])
                                   for stage in samples[:4])):
                        raise ValueError('invalid execution rollout samples')
                    initial_x = [stage[0] for stage in samples[:4]]
                    if initial_x != before_x or rollout['x'][-1] != after_x:
                        raise ValueError('execution endpoint differs from recorded state')
                    margins = rollout.get('margins')
                    if (not isinstance(margins, list) or len(margins) != len(MARGIN_NAMES)
                            or any(not number(v) for v in margins)):
                        raise ValueError('invalid executed constraint margins in archive')
                    truth_violations += int(min(margins) < -1e-7)
                    for name, value in zip(MARGIN_NAMES, margins):
                        observed_margins[name] = min(observed_margins.get(name, math.inf), value)
                elif end != start or after_x != before_x:
                    raise ValueError('uncommitted decision changed time or state')
                else:
                    refusal_seen = True
                last_time = end
                last_x = after_x
                attempted += 1
                committed += int(execution is not None)
    check_evidence_endpoints(header, footer, row, case)
    if timeline and (attempted != stats['attempted_steps'] or committed != stats['committed_steps']
                     or last_time != footer['t_end']):
        raise ValueError("archive decision counts or terminal time disagree")
    if timeline:
        if (observed_margins != stats.get('minimum_margins')
                or truth_violations != stats.get('actual_truth_violation_steps')):
            raise ValueError('archive executed margins or violation count disagree')
        initial = header['initial_state']['attributes']
        if (not number(initial.get('s0')) or last_x[0] != row['h_end']
                or last_x[1] != row['V_end']
                or not math.isclose((last_x[3]-initial['s0'])/1000., row['range_km'],
                                    rel_tol=0., abs_tol=1e-7)):
            raise ValueError('archive final state disagrees with recorded endpoint')
    return timeline


def check_evidence_endpoints(header, footer, row, case):
    ctrl = row['controller']
    roles = {'legacy_pc': 'strong_pc_morph', 'mbrl_policy': 'mbrl_policy_morph',
             'legacy_pc_learned_drag': 'learned_drag_pc_morph'}
    meta = header.get('metadata', {})
    if (header.get('schema') != 'plan-flight-evidence/1' or header.get('kind') != 'header'
            or meta.get('case') != case['case_id'] or meta.get('method') != roles.get(ctrl['kind'])):
        raise ValueError("evidence header does not match case/controller")
    for key in ('policy_sha256', 'model_sha256'):
        if key in ctrl and meta.get(key) != ctrl[key]:
            raise ValueError(f"evidence {key} mismatch")
    if footer is None or footer.get('kind') != 'outcome':
        raise ValueError("missing terminal evidence outcome")
    for key in ('G', 'hit', 'reason', 't_end', 'feasible', 'range_km', 'V_end', 'h_end',
                'dD_km', 'dV_mps', 'failure_category', 'physical_violation', 'total_failure',
                'n_switches', 'channels', 'min_margin', 'evidence_stats'):
        if footer[key] != row[key]:
            raise ValueError(f"evidence outcome disagrees on {key}")
    if footer['target'] != case['target']['name'] or footer['exception'] is not None:
        raise ValueError("evidence target mismatch or recorded exception")
    for key, field in [('target_range_km', 'range_km'), ('target_speed_mps', 'speed_mps')]:
        if key in footer and footer[key] != case['target'][field]:
            raise ValueError(f"archived {key} differs from the case manifest")


def audit_rows(rows, methods, cases, identities=None, evidence=None, cfg=None):
    """Errors refer to original 1-based JSONL lines, including both copies of a duplicate."""
    from target_rl import config
    if cfg is None:
        cfg = config.load(config.ROOT / 'configs/v4r_decision_restart_s23.yaml')
    duration_s, reward_bounds = validate_paired_config(cfg)
    by_case = validate_manifest(cases, methods)
    seen = {}
    errors = []
    missing_fields = Counter()
    verified_timelines = 0
    for line, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("row must be an object")
            key = row.get('method'), row.get('case_id')
            if key[0] not in methods or key[1] not in by_case:
                raise ValueError(f"unknown method or case {key}")
            if key in seen:
                raise ValueError(f"duplicate {key}, first seen on line {seen[key]}")
            seen[key] = line
            check_row(row, by_case[key[1]], cfg, duration_s, reward_bounds)
            if identities is not None:
                check_controller(row, identities)
            if evidence is not None:
                verified_timelines += int(check_evidence(evidence, row, by_case[key[1]]))
            missing_fields.update(k for k in ('exception', 'target') if k not in row)
        except (InvalidScientificOutcome, KeyError, TypeError, ValueError, AttributeError, OSError, OverflowError, EOFError) as exc:
            errors.append(f"line {line}: {exc}")
    for method in methods:
        missing = [cid for cid in by_case if (method, cid) not in seen]
        if missing:
            errors.append(f"{method}: missing {len(missing)} cases: {', '.join(missing)}")
    return dict(status='INVALID' if errors else 'VALID', errors=errors, expected=len(methods)*len(cases),
                missing_flat_fields=dict(missing_fields),
                decision_timelines_verified=verified_timelines,
                controller_identity=('NOT_VERIFIED' if identities is None else 'INVALID' if errors else 'VERIFIED'),
                evidence_files=('NOT_VERIFIED' if evidence is None else 'INVALID' if errors else 'DIGEST_HEADER_OUTCOME_VERIFIED'))


def require_valid(report):
    if report['errors']:
        raise ValueError('\n'.join(report['errors']))


def stratum_summary(rows):
    n = len(rows)
    return dict(cases=n, hits=sum(r['hit'] for r in rows),
                mean_G=sum(r['G'] for r in rows)/n,
                mean_abs_dD_km=sum(abs(r['dD_km']) for r in rows)/n,
                mean_abs_dV_mps=sum(abs(r['dV_mps']) for r in rows)/n,
                terminal_error_denominators=terminal_errors(rows),
                failure_categories=dict(Counter(r['failure_category'] for r in rows)))


def timing_and_events(rows):
    def all_or_unrecorded(values):
        if not all(number(v) and v >= 0 for v in values):
            return None
        return sum(values)/len(values)
    stats = [r['evidence_stats'] for r in rows]
    solver_calls = {}
    for stage in ('pre', 'post'):
        counts = [s.get('oracle_solver_calls', {}).get(stage) for s in stats]
        solver_calls[stage] = sum(counts) if all(type(n) is int and n >= 0 for n in counts) else None
    complete = [r for r in rows if completed(r)]
    incomplete = [r for r in rows if not completed(r)]
    return dict(unit='mean cumulative wall seconds per flight; measured component scopes may overlap',
                wall_s_scope='case flight only; first-use setup may be included, external setup is not allocated',
                all_flights=len(rows), completed_flights=len(complete), early_terminated_flights=len(incomplete),
                flight_wall_s=all_or_unrecorded([r['wall_s'] for r in rows]),
                completed_flight_wall_s=all_or_unrecorded([r['wall_s'] for r in complete]) if complete else None,
                early_terminated_flight_wall_s=(all_or_unrecorded([r['wall_s'] for r in incomplete])
                                                if incomplete else None),
                plan_inference_wall_s=all_or_unrecorded([r['controller'].get('inference_wall_s') for r in rows]),
                pc_optimization_wall_s=all_or_unrecorded([r['controller'].get('optimization_wall_s') for r in rows]),
                recording_wall_s=all_or_unrecorded([s.get('recording_wall_s') for s in stats]),
                nominal_audit_rejections=sum(s['nominal_audit_rejections'] for s in stats),
                oracle_attempts=sum(s['oracle_attempts'] for s in stats),
                oracle_solver_calls=solver_calls, separately_unrecorded_wall_s=[
                    'initialization_and_compilation', 'coarse_prediction', 'ocp_only'],
                not_separately_identified_wall_s=[
                    'initialization_and_compilation', 'coarse_prediction', 'ocp_only'],
                certification_rejected_flights=sum(r['failure_category'] == 'CERTIFICATION_REJECTED' for r in rows),
                physical_violation_flights=sum(r['physical_violation'] for r in rows))
