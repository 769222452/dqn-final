"""Descriptive stopping rule for the frozen full-flight DAgger protocol."""
from __future__ import annotations

import math


def _validate_guard(rows, cfg, minimum, maximum):
    """Reject missing or nonnumeric evidence before applying the new rule."""
    window, streak = cfg['window'], cfg['consecutive_windows']
    if (any(type(v) is not int for v in (window, streak, minimum, maximum))
            or not 2 <= window <= minimum <= maximum or streak < 1 or len(rows) > maximum):
        raise ValueError('invalid convergence window, streak or generation count')
    for key in ('max_development_gap', 'max_development_span', 'max_development_slope',
                'best_hit_rate_relative_improvement_limit', 'normalized_policy_difference_limit',
                'validation_deterioration_limit'):
        value = cfg.get(key)
        if (type(value) not in (float, int) or not math.isfinite(value) or value < 0
                or (key.startswith('max_development_') and value > 1)):
            raise ValueError(f'invalid convergence limit: {key}')
    for i, row in enumerate(rows, 1):
        for key in ('development_hit_rate', 'normalized_policy_difference', 'internal_validation_error'):
            value = row.get(key)
            if (type(value) not in (float, int) or not math.isfinite(value) or value < 0
                    or (key != 'internal_validation_error' and value > 1)):
                raise ValueError(f'invalid convergence input at generation {i}: {key}')


def _development_guard(current, best, cfg):
    """Absolute hit-rate units. Slope is the least-squares change per generation."""
    y = [row['development_hit_rate'] for row in current]
    x = [i - (len(y)-1)/2 for i in range(len(y))]
    slope = math.fsum(t*v for t, v in zip(x, y)) / sum(t*t for t in x)
    gap = best - y[-1]
    span = max(y) - min(y)
    return dict(development_gap=gap, development_span=span, development_slope=slope,
                development_guard_passed=(gap <= cfg['max_development_gap']
                                          and span <= cfg['max_development_span']
                                          and abs(slope) <= cfg['max_development_slope']))


def assess(rows, cfg, minimum, maximum):
    # Absence of a rule preserves the historical decision and output schema.
    rule = cfg.get('rule', 'legacy_v1')
    if rule not in ('legacy_v1', 'development_guard_v2'):
        raise ValueError('unknown convergence rule')
    if rule == 'development_guard_v2':
        _validate_guard(rows, cfg, minimum, maximum)
    n = len(rows)
    w = cfg['window']
    windows = []
    for end in range(w, n + 1):
        current = rows[end-w:end]
        earlier = rows[:end-w]
        previous_best = max((r['development_hit_rate'] for r in earlier), default=None)
        current_best = max(r['development_hit_rate'] for r in rows[:end])
        improvement = (0. if previous_best is None else
                       max(0., (current_best-previous_best)/max(previous_best, 1e-12)))
        differences = [r['normalized_policy_difference'] for r in current[1:]]
        policy_difference = sum(differences)/len(differences) if differences else float('inf')
        start = current[0]['internal_validation_error']
        finish = current[-1]['internal_validation_error']
        deterioration = (finish-start)/max(abs(start), 1e-12)
        stable = (improvement < cfg['best_hit_rate_relative_improvement_limit']
                  and policy_difference < cfg['normalized_policy_difference_limit']
                  and deterioration <= cfg['validation_deterioration_limit'])
        guard = {}
        if rule == 'development_guard_v2':
            guard = _development_guard(current, current_best, cfg)
            stable = stable and guard['development_guard_passed']
        windows.append(dict(generation=end, stable=stable, best_hit_rate_relative_improvement=improvement,
                            mean_normalized_policy_difference=policy_difference,
                            validation_deterioration=deterioration, **guard))
    streak = 0
    for row in reversed(windows):
        if not row['stable']:
            break
        streak += 1
    if n >= minimum and streak >= cfg['consecutive_windows']:
        status = 'EMPIRICALLY_STABLE'
    elif n >= maximum:
        status = 'MAX_GENERATIONS_REACHED'
    elif n < minimum or len(windows) < cfg['consecutive_windows']:
        status = 'INSUFFICIENT_EVIDENCE'
    else:
        status = 'UNSTABLE'
    result = dict(status=status, generations=n, stable_window_streak=streak, windows=windows,
                  mathematical_convergence=False)
    if rule == 'development_guard_v2':
        result['rule'] = rule
    return result
