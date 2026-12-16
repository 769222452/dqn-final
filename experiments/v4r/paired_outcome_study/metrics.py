"""Offline paired regression diagnostics on the same normalized label rows.

A case has multiple visits. Collapse visits to a case statistic, average cases
within scenario, then bootstrap paired scenario differences. Intervals describe
sampling of represented scenarios conditional on the fitted models, not seed
variation or task outcomes.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

import numpy as np


_METRICS = (
    "mse", "change_mse", "change_relative_mse", "change_direction_rate",
    "change_cosine", "change_amplitude_ratio", "hold_mse", "hold_rms",
)
_REPLICATES = 10_000


def _matrix(data, n):
    a = np.asarray(data)
    if a.dtype.kind not in "fiu" or a.shape != (n, 6):
        raise ValueError("expected numeric (rows, 6) matrices")
    # Subtraction and scaling of an exactly clipped label may differ by a few ulps.
    if not np.isfinite(a).all() or np.any((a < -1e-12) | (a > 1.0 + 1e-12)):
        raise ValueError("nonfinite or unnormalized panel value")
    return np.clip(a.astype(float), 0., 1.) - 0.5


def _case(case, scenario, group, target, predictions):
    norm = np.linalg.norm(target, axis=1)
    changed = norm > 0.
    n = int(changed.sum())
    mag = {k: np.linalg.norm(p, axis=1) for k, p in predictions.items()}
    # A direction is undefined for a zero vector. Compare both fits on precisely
    # the same rows and expose what was omitted, including all-zero predictions.
    valid = changed & (mag["baseline"] > 0.) & (mag["balanced"] > 0.)
    energy = float(np.mean(target[changed] ** 2)) if n else None
    out = dict(
        case=case, scenario=scenario, group=group, n_rows=len(target),
        n_change=n, n_hold=len(target) - n, n_direction=int(valid.sum()),
        change_target_rms=energy ** 0.5 if n else None,
    )
    for model, p in predictions.items():
        err = (p - target) ** 2
        change = float(err[changed].mean()) if n else None
        hold = float(err[~changed].mean()) if n < len(target) else None
        cos = None
        if valid.any():
            dot = (target[valid] * p[valid]).sum(axis=1)
            cos = np.clip(dot / (norm[valid] * mag[model][valid]), -1., 1.)
        metrics = dict(
            mse=float(err.mean()),
            change_mse=change,
            change_relative_mse=change / energy if n else None,
            change_direction_rate=float((cos > 0.).mean()) if cos is not None else None,
            change_cosine=float(cos.mean()) if cos is not None else None,
            change_amplitude_ratio=(float(np.mean(p[changed] ** 2)) / energy) ** 0.5 if n else None,
            hold_mse=hold,
            hold_rms=hold ** 0.5 if hold is not None else None,
            zero_on_change=int(np.sum(changed & (mag[model] == 0.))),
        )
        out.update({f"{model}_{k}": v for k, v in metrics.items()})
    return out


def _summary(rows, seed):
    by_scenario = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario"]].append(row)
    metrics = {}
    for metric in _METRICS:
        key_a, key_b = "baseline_" + metric, "balanced_" + metric
        cases = 0
        paired = []
        for sid in sorted(by_scenario):
            values = [(r[key_a], r[key_b]) for r in by_scenario[sid] if r[key_a] is not None]
            if values:
                paired.append(np.mean(values, axis=0))
                cases += len(values)
        m = dict(n_cases=cases, n_scenarios=len(paired), baseline=None, balanced=None,
                 delta=None, ci95=None)
        if paired:
            a, b = np.array(paired).T
            diff = b - a
            m.update(baseline=float(a.mean()), balanced=float(b.mean()), delta=float(diff.mean()))
            if len(diff) >= 2:
                # Reuse the same cluster draws for metrics with the same support.
                rng = np.random.default_rng(seed)
                means = np.empty(_REPLICATES)
                for i in range(0, len(means), 256):
                    block = means[i:i + 256]
                    idx = rng.integers(len(diff), size=(len(block), len(diff)))
                    block[:] = diff[idx].mean(axis=1)
                m["ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
        metrics[metric] = m
    fields = ("n_rows", "n_change", "n_hold", "n_direction",
              "baseline_zero_on_change", "balanced_zero_on_change")
    stats = {name: sum(r[name] for r in rows) for name in fields}
    pooled = {model: sum(r[model + "_mse"] * r["n_rows"] for r in rows) / stats["n_rows"]
              for model in ("baseline", "balanced")}
    return dict(n_cases=len(rows), n_scenarios=len(by_scenario), **stats,
                pooled_label_mse=pooled, metrics=metrics)


def compare_panel(cases, scenarios, groups, y, baseline, balanced, *, seed=17):
    """Return strict-JSON summaries and flat per-case rows of eligible labels.

    Each matrix has shape (n, 6), with an exact hold encoded as (0.5,)*6.
    groups maps a case to a preassigned group. Cases with no eligible rows
    are not observable here and must remain in the caller's coverage ledger.
    """
    cases = np.asarray(cases, dtype=object)
    scenarios = np.asarray(scenarios, dtype=object)
    if cases.ndim != 1 or not cases.size or scenarios.shape != cases.shape:
        raise ValueError("expected paired nonempty one-dimensional identifiers")
    if not isinstance(groups, Mapping) or type(seed) is not int or seed < 0:
        raise ValueError("invalid group map or seed")
    target, a, b = (_matrix(v, len(cases)) for v in (y, baseline, balanced))
    indices, ids = defaultdict(list), {}
    for i, (case, scenario) in enumerate(zip(cases, scenarios)):
        if not all(isinstance(s, str) and s.strip() for s in (case, scenario)):
            raise ValueError("invalid case or scenario")
        group = groups.get(case)
        if not isinstance(group, str) or not group.strip():
            raise ValueError("missing case group")
        if ids.setdefault(case, scenario) != scenario:
            raise ValueError("case appears in more than one scenario")
        indices[case].append(i)

    rows, grouped = [], defaultdict(list)
    for case, idx in sorted(indices.items()):
        row = _case(str(case), str(ids[case]), str(groups[case]), target[idx],
                    dict(baseline=a[idx], balanced=b[idx]))
        rows.append(row)
        grouped[row["group"]].append(row)
    summary = dict(
        bootstrap=dict(seed=seed, replicates=_REPLICATES, confidence=0.95, unit="scenario",
                       difference="balanced_minus_baseline", aggregation="case_then_scenario"),
        overall=_summary(rows, seed),
        groups={k: _summary(v, seed) for k, v in sorted(grouped.items())},
    )
    return summary, rows
