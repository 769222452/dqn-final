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
    if duration_s is None or reward_bounds is None:
        from target_rl import config
        from .paired_evidence import validate_paired_config
        resolved_duration, resolved_bounds = validate_paired_config(config.load() if cfg is None else cfg)
        duration_s = resolved_duration if duration_s is None else duration_s
        reward_bounds = resolved_bounds if reward_bounds is None else reward_bounds
    if not isinstance(result, dict):
        raise InvalidScientificOutcome(f'{context}: result is not an object')
    category = result.get('failure_category')
    if category not in _VALID_CATEGORIES:
        raise InvalidScientificOutcome(f'{context}: non-scientific category {category!r}')
    if result.get('exception') is not None:
        raise InvalidScientificOutcome(f'{context}: propagated program exception')
    if result.get('reason') in (None, ''):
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
    if result.get('evidence_stats', {}).get('nonfinite_executed_samples'):
        raise InvalidScientificOutcome(f'{context}: nonfinite executed sample')
    return result


def validate_payload(value, *, context='V4R job', cfg=None):
    """Check every nested certified terminal before publishing a job result."""
    if not isinstance(value, dict):
        raise InvalidScientificOutcome(f'{context}: job output is not an object')
    checked = 0
    for key in ('result', 'outcome', 'baseline', 'candidate'):
        part = value.get(key)
        if isinstance(part, dict) and 'failure_category' in part:
            validate_outcome(part, context=f'{context}/{key}', cfg=cfg)
            checked += 1
        elif isinstance(part, dict) and key == 'outcome' and isinstance(part.get('result'), dict):
            validate_outcome(part['result'], context=f'{context}/outcome/result', cfg=cfg)
            checked += 1
    if not checked:
        raise InvalidScientificOutcome(f'{context}: no certified terminal result')
    return value
