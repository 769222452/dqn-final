"""Predeclared empirical stopping rule, never a mathematical convergence claim."""
from __future__ import annotations


def assess(rows: list[dict], cfg: dict, min_generations: int, max_generations: int) -> dict:
    n = len(rows)
    window = cfg['window']
    flags = []
    details = []
    for end in range(window, n + 1):
        current = rows[end - window:end]
        previous = rows[:end - window]
        reference = min(float(r['development_cost']) for r in previous) if previous else float('inf')
        now = min(float(r['development_cost']) for r in rows[:end])
        relative_gain = 0. if not previous else max(0., (reference - now) / max(abs(reference), 1e-12))
        costs = [float(r['development_cost']) for r in current]
        spread = (max(costs) - min(costs)) / max(abs(min(costs)), 1e-12)
        differences = [float(r['normalized_policy_difference']) for r in current[1:]]
        mean_diff = sum(differences) / len(differences) if differences else float('inf')
        first_val = float(current[0]['validation_loss'])
        last_val = float(current[-1]['validation_loss'])
        deterioration = (last_val - first_val) / max(abs(first_val), 1e-12)
        stable = (relative_gain < cfg['best_cost_relative_improvement_limit']
                  and spread < cfg['dev_cost_spread_limit']
                  and mean_diff < cfg['normalized_policy_difference_limit']
                  and deterioration <= cfg['validation_deterioration_limit'])
        flags.append(stable)
        details.append(dict(generation=end, stable=stable, best_relative_improvement=relative_gain,
                            development_cost_spread=spread, mean_normalized_policy_difference=mean_diff,
                            validation_deterioration=deterioration))
    streak = 0
    for flag in reversed(flags):
        if not flag:
            break
        streak += 1
    if n >= min_generations and streak >= cfg['stable_windows']:
        status = 'EMPIRICALLY_STABLE'
    elif n >= max_generations:
        status = 'MAX_GENERATIONS_REACHED'
    elif n < min_generations or len(flags) < cfg['stable_windows']:
        status = 'INSUFFICIENT_EVIDENCE'
    else:
        status = 'UNSTABLE'
    return dict(status=status, generation=n, consecutive_stable_windows=streak,
                windows=details)
