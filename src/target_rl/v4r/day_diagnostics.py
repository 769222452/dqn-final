"""Read-only diagnostics; these numbers never select or refit a policy."""
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from .learning import dataset, scores, choose, _validation_metrics


def coverage(rows):
    return dict(states=len(rows), independent_scenarios=len({r['scenario_id'] for r in rows}),
        targets=dict(Counter(r['case_id'].rsplit('_', 1)[-1] for r in rows)),
        time_layers=dict(Counter('early' if r['t'] < 400 else 'middle' if r['t'] < 800 else 'late'
                                 for r in rows)),
        times=dict(sorted(Counter(str(r['t']) for r in rows).items())))


def learning_diagnostics(labels, parent, cfg, stage):
    if stage is None:
        return None
    d = dataset(labels, parent, cfg)
    held = np.flatnonzero(np.isin(d['groups'], stage['validation']['groups']))
    score, mean, spread = scores(stage['members'], d['X'][held], d['a0'][held], stage['beta'])
    selected = choose(score, d['a0'][held], stage['margin'])
    if 'trust_guard' in stage:
        from .trust_learning import guarded_choose
        selected = guarded_choose(stage, d['X'][held], d['a0'][held])
    metrics = _validation_metrics(d, held, selected)
    correlations = []
    for prediction, truth in zip(mean, d['A'][held]):
        if np.ptp(prediction) > 0 and np.ptp(truth) > 0:
            correlations.append(float(spearmanr(prediction, truth).statistic))
    states = {(r['case_id'], float(r['t'])): r for r in labels}
    held_states = [r for r in states.values() if r['scenario_id'] in stage['validation']['groups']]
    return dict(grouped_margin_metrics=stage['validation']['candidates'],
        selected_margin=stage['margin'], selected_metrics=metrics,
        decision_change_fraction=metrics['selected_nonparent']/metrics['states'],
        held_coverage=coverage(held_states),
        mean_within_state_spearman=float(np.mean(correlations)) if correlations else None,
        nonconstant_ranked_states=len(correlations),
        held_action_advantages=dict(positive=int(np.sum(d['A'][held] > 1e-9)),
                                    negative=int(np.sum(d['A'][held] < -1e-9)),
                                    zero=int(np.sum(np.abs(d['A'][held]) <= 1e-9))),
        note=('Outer grouped validation, unused for margin selection; not an independent deployment test'
              if 'trust_guard' in stage else
              'Margin-selection holdout diagnostics, not an independent deployment evaluation'))
