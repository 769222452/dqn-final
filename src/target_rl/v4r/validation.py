"""Fail closed before a certified run can become a scientific V4R record."""

from __future__ import annotations

import math


class InvalidScientificOutcome(RuntimeError):
    """An incomplete or engineering-failed run is not a measured return."""


_VALID_CATEGORIES = {
    'COMPLETED_HIT', 'COMPLETED_MISS', 'PHYSICAL_CONSTRAINT_VIOLATION',
    'AERODYNAMIC_MODEL_DOMAIN_EXIT', 'CERTIFICATION_REJECTED',
    'EXECUTION_REJECTED',
}


def validate_outcome(result, *, context='V4R certified flight', cfg=None,
                     duration_s=None, reward_bounds=None):
    """Require an explicit scientific terminal and finite reward/endpoint fields.

    Scientific failures stay in the denominator. Program, numerical, missing
    and ambiguous terminals stop the stage and retain their attempt evidence.
    """
    if cfg is None:
        from target_rl import config
        cfg = config.load()
    if duration_s is None or reward_bounds is None:
        from .paired_evidence import validate_paired_config
        resolved_duration, resolved_bounds = validate_paired_config(cfg)
        duration_s = resolved_duration if duration_s is None else duration_s
        reward_bounds = resolved_bounds if reward_bounds is None else reward_bounds
    if not isinstance(result, dict):
        raise InvalidScientificOutcome(f'{context}: result is not an object')
    category = result.get('failure_category')
    if category not in _VALID_CATEGORIES:
        raise InvalidScientificOutcome(f'{context}: non-scientific category {category!r}')
    if result.get('exception') is not None:
        raise InvalidScientificOutcome(f'{context}: propagated program exception')
    if not isinstance(result.get('reason'), str) or not result['reason']:
        raise InvalidScientificOutcome(f'{context}: missing terminal reason')
    for name in ('G', 't_end', 'range_km', 'V_end', 'dD_km', 'dV_mps'):
        value = result.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise InvalidScientificOutcome(f'{context}: missing/nonfinite {name}')
    reward_min, reward_max = reward_bounds
    if not reward_min - 1e-7 <= result['G'] <= reward_max + 1e-7:
        raise InvalidScientificOutcome(f'{context}: reward outside frozen range')
    if not 0 <= result['t_end'] <= duration_s + 1e-7:
        raise InvalidScientificOutcome(f'{context}: terminal time outside task')
    if result['reason'] == 'END' and abs(result['t_end'] - duration_s) > 1e-7:
        raise InvalidScientificOutcome(f'{context}: END without {duration_s:g} s completion')
    if category in ('COMPLETED_HIT', 'COMPLETED_MISS') and result['reason'] != 'END':
        raise InvalidScientificOutcome(f'{context}: completed category without END')
    stats = result.get('evidence_stats', {})
    if not isinstance(stats, dict) or stats.get('nonfinite_executed_samples'):
        raise InvalidScientificOutcome(f'{context}: nonfinite executed sample')
    _validate_terminal(result, cfg, stats, context)
    return result


def _validate_terminal(row, cfg, stats, context):
    from target_rl.plan_evidence import classify_failure

    def fail(message):
        raise InvalidScientificOutcome(f'{context}: {message}' if context else message)

    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    for field in ('min_margin', 'h_end', 'wall_s', 'target_range_km', 'target_speed_mps'):
        if field in row and not finite(row[field]):
            fail(f'nonfinite {field}')
    if 'wall_s' in row and row['wall_s'] < 0:
        fail('negative wall time')
    for alias, field in (('G_end', 'G'), ('dD', 'dD_km'), ('dV', 'dV_mps')):
        if alias in row and (not finite(row[alias]) or row[alias] != row[field]):
            fail(f'{alias} disagrees with {field}')
    for endpoint, target, error in (('range_km', 'target_range_km', 'dD_km'),
                                    ('V_end', 'target_speed_mps', 'dV_mps')):
        if target in row and not math.isclose(row[endpoint]-row[target], row[error],
                                              rel_tol=0., abs_tol=1e-7):
            fail(f'{error} disagrees with recorded target')
    margins = stats.get('minimum_margins', {})
    if not isinstance(margins, dict) or not all(isinstance(k, str) and finite(v)
                                                for k, v in margins.items()):
        fail('invalid executed margins')
    if 'actual_truth_violation_steps' in stats and (
            type(stats['actual_truth_violation_steps']) is not int or
            stats['actual_truth_violation_steps'] < 0):
        fail('invalid truth violation count')
    if type(row.get('hit')) is not bool:
        fail('missing/invalid hit')
    category = row['failure_category']
    complete = category in ('COMPLETED_HIT', 'COMPLETED_MISS')
    if (row['reason'] == 'END') != complete:
        fail('terminal reason contradicts failure category')
    truth = classify_failure(row, stats, row.get('exception'))
    if truth['failure_category'] != category:
        fail('failure_category contradicts recorded reason or evidence')
    # Older compact results omit some redundant flags. Never coerce a supplied value.
    for name, expected in dict(feasible=complete, failed=not complete, total_failure=not complete,
                               physical_violation=truth['physical_violation'],
                               numerical_failure=False, aerodynamic_domain_exit=truth['aerodynamic_domain_exit']).items():
        if name in row and row[name] is not expected:
            fail(f'inconsistent terminal flags: {name}')
    if 'min_margin' in row and ((row['min_margin'] < -1e-7) != truth['physical_violation']):
        fail('physical violation contradicts minimum margin')
    if margins and ((min(margins.values()) < -1e-7) != truth['physical_violation']):
        fail('physical violation contradicts executed margins')
    limits, reward = cfg['hit'], cfg['reward']
    dr, dv = row['dD_km'], row['dV_mps']
    hit = complete and abs(dr) <= limits['range_km'] and abs(dv) <= limits['speed_mps']
    if row['hit'] != hit or (category == 'COMPLETED_HIT') != hit:
        fail('hit contradicts terminal status or frozen tolerances')
    if not complete:
        expected = reward['violation']
    elif hit:
        expected = reward['hit_bonus']
    elif reward.get('shape') == 'log_tol':
        z = math.hypot(dr / limits['range_km'], dv / limits['speed_mps'])
        expected = -min(0.5 * math.log2(max(z, 1.0)), reward['miss_cap'])
    else:
        z = math.hypot(dr / reward['range_scale_km'], dv / reward['speed_scale_mps'])
        expected = -min(z, reward['miss_cap'])
    atol = 1e-12 if complete and not hit else 0.
    if not math.isclose(row['G'], expected, rel_tol=0., abs_tol=atol):
        fail(f"G disagrees with frozen terminal reward: recorded={row['G']}, expected={expected}")


def validate_payload(value, *, context='V4R job', cfg=None):
    """Check every nested certified terminal before publishing a job result."""
    if not isinstance(value, dict):
        raise InvalidScientificOutcome(f'{context}: job output is not an object')
    keys = set(value).intersection(('result', 'outcome', 'baseline', 'candidate'))
    if not keys:
        raise InvalidScientificOutcome(f'{context}: no certified terminal result')
    if keys not in ({'result'}, {'outcome'}, {'baseline', 'candidate'}):
        raise InvalidScientificOutcome(f'{context}: incomplete or ambiguous terminal payload')
    for key in sorted(keys):
        part = value[key]
        if key == 'outcome' and isinstance(part, dict) and 'result' in part:
            if 'failure_category' in part:
                raise InvalidScientificOutcome(f'{context}: ambiguous nested outcome')
            validate_payload(part, context=f'{context}/outcome', cfg=cfg)
        else:
            validate_outcome(part, context=f'{context}/{key}', cfg=cfg)
    if 'advantage' in value and 'candidate' in value:
        gain = value['advantage']
        if type(gain) not in (int, float) or gain != value['candidate']['G']-value['baseline']['G']:
            raise InvalidScientificOutcome(f'{context}: advantage disagrees with terminal returns')
    return value
