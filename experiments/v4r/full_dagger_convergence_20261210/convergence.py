"""Descriptive stopping rule for the frozen full-flight DAgger protocol."""
from __future__ import annotations


def assess(rows, cfg, minimum, maximum):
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
        windows.append(dict(generation=end, stable=stable, best_hit_rate_relative_improvement=improvement,
                            mean_normalized_policy_difference=policy_difference,
                            validation_deterioration=deterioration))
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
    return dict(status=status, generations=n, stable_window_streak=streak, windows=windows,
                mathematical_convergence=False)
