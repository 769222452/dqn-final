"""Read-only diagnostics for one collection, a complete cohort history, or a new panel.

These summaries never select a model or supply labels.  Model and experiment
identity must already have been checked before passing compact records here.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
from math import ceil, fsum, isfinite

import numpy as np

from target_rl.plan_identity import content_hash
from .admission import _STRATA as STRATA
from target_rl.v4r.policy_control import LABEL_STATUSES, TRAINABLE_LABEL_STATUSES
from target_rl.v4r.validation import _VALID_CATEGORIES

# An audit may describe these additional failures even when the training
# driver has correctly refused to accept them as scientific observations.
_CATEGORIES = _VALID_CATEGORIES | {"NUMERICAL_FAILURE", "OTHER_FAILURE"}


def _identifier(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("expected a nonempty identifier")
    return value


def _case(row):
    if not isinstance(row, dict):
        raise ValueError("expected a case record")
    key = _identifier(row.get("case_id"))
    prefix, _, letter = key.rpartition("_")
    if not prefix or letter not in STRATA or row.get("stratum", letter) not in (letter, STRATA[letter]):
        raise ValueError(f"invalid case or stratum {key}")
    return key, letter


def _outcome(row, *, require_hit=False):
    category = row.get("failure_category") if isinstance(row, dict) else None
    if not isinstance(category, str) or category not in _CATEGORIES:
        raise ValueError(f"unknown or incomplete outcome {category!r}")
    if "G" in row and (type(row["G"]) not in (int, float) or not isfinite(row["G"])):
        raise ValueError("nonfinite reward")
    failed = category not in ("COMPLETED_HIT", "COMPLETED_MISS")
    flags = dict(
        hit=category == "COMPLETED_HIT",
        failed=failed,
        total_failure=failed,
        feasible=not failed,
        physical_violation=category == "PHYSICAL_CONSTRAINT_VIOLATION",
        numerical_failure=category == "NUMERICAL_FAILURE",
    )
    if (require_hit and "hit" not in row) or any(row.get(k, v) is not v for k, v in flags.items()):
        raise ValueError("missing or inconsistent outcome flag")
    return category


def _label_totals(rows):
    raw, corrections = Counter(), Counter()
    short = zero = eligible_initial = 0
    for row in rows:
        statuses = row["statuses"]
        raw.update(statuses)
        corrections.update(statuses[1:])
        short += len(statuses) < 2
        zero += not any(s in TRAINABLE_LABEL_STATUSES for s in statuses[1:])
        # Aggregate.add omits the entire visit when there is no second label.
        eligible_initial += len(statuses) >= 2 and statuses[0] in TRAINABLE_LABEL_STATUSES
    available = sum(corrections[s] for s in TRAINABLE_LABEL_STATUSES)
    n_corrections = sum(corrections.values())
    return dict(
        visits=len(rows),
        short_visits=short,
        zero_usable_corrections=zero,
        raw_labels=sum(raw.values()),
        eligible_labels=eligible_initial + available,
        eligible_initial=eligible_initial,
        raw_corrections=n_corrections,
        eligible_corrections=available,
        correction_coverage=available / n_corrections if n_corrections else None,
        statuses=dict(raw),
        correction_statuses=dict(corrections),
        excluded_statuses={k: n for k, n in raw.items() if k not in TRAINABLE_LABEL_STATUSES},
    )


def _grouped_labels(rows, keys):
    result = _label_totals(rows)
    for key, children in keys.items():
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        result["by_" + key] = {k: _grouped_labels(v, children) for k, v in sorted(groups.items())}
    return result


def summarize_labels(visits):
    """Summarize one round. Keep short visits, failed outcomes and unusable labels.

    Counts describe status eligibility before any sampling or deduplication.
    The correction denominator excludes the first label and includes every
    observed subsequent label. Empty denominators produce JSON null.
    """
    seen, folds, rows = set(), {}, []
    for visit in visits:
        key, letter = _case(visit)
        fold = visit.get("fold")
        if key in seen or fold not in ("fit", "holdout"):
            raise ValueError(f"duplicate case or unknown fold {key}")
        if folds.setdefault(key.rsplit("_", 1)[0], fold) != fold:
            raise ValueError(f"scenario split across folds {key}")
        seen.add(key)
        statuses = visit.get("statuses")
        if not isinstance(statuses, (list, tuple)) or any(
            not isinstance(s, str) or s not in LABEL_STATUSES for s in statuses
        ):
            raise ValueError(f"invalid label statuses {key}")
        rows.append(dict(statuses=statuses, fold=fold, stratum=letter, outcome=_outcome(visit)))
    if not rows:
        raise ValueError("empty collection")
    split = {"stratum": {"outcome": {}}, "outcome": {}}
    return _grouped_labels(rows, {"fold": split, **split})


def persistence(history, cases):
    """Compare complete generations in input order, pairing by case and scenario.

    The overlap matrix counts distinct never-successful cases that have ever
    had both outcomes across generations. Its diagonal gives marginal counts.
    """
    expected, pairs, scenarios = {}, defaultdict(list), {}
    for case in cases:
        key, letter = _case(case)
        sid = _identifier(case.get("scenario_id"))
        if key in expected:
            raise ValueError(f"duplicate manifest case {key}")
        if scenarios.setdefault(sid, case.get("scenario")) != case.get("scenario"):
            raise ValueError(f"inconsistent scenario parameters {sid}")
        expected[key] = sid
        pairs[sid].append(letter)
    if not expected or any(sorted(labels) != ["0", "1"] for labels in pairs.values()):
        raise ValueError("manifest needs exactly one slot 0 and one slot 1 per scenario")
    seen_hits, failures, adjacent = Counter(), defaultdict(set), []
    previous = None
    for n, generation in enumerate(history, 1):
        returned, hits = set(), set()
        for row in generation:
            key, _ = _case(row)
            if (
                key in returned
                or key not in expected
                or row.get("scenario_id") != expected[key]
                or ("scenario" in row and row["scenario"] != scenarios[expected[key]])
            ):
                raise ValueError(f"duplicate or unpaired generation {n} case {key}")
            returned.add(key)
            status = _outcome(row, require_hit=True)
            if row["hit"]:
                hits.add(key)
            else:
                failures[key].add(status)
        if returned != set(expected):
            raise ValueError(f"incomplete generation {n} ({len(returned)}/{len(expected)})")
        if previous is not None:
            adjacent.append(
                dict(
                    generation=n,
                    rescued=len(hits - previous),
                    lost=len(previous - hits),
                    kept=len(previous & hits),
                    neither=len(returned - previous - hits),
                    net=len(hits) - len(previous),
                )
            )
        previous = hits
        seen_hits.update(hits)
    if previous is None:
        raise ValueError("no complete generations")
    count = len(adjacent) + 1

    def partition(keys):
        always = sum(seen_hits[k] == count for k in keys)
        never = sum(seen_hits[k] == 0 for k in keys)
        return dict(n=len(keys), always=always, never=never, mixed=len(keys) - always - never)

    never_ids = sorted(expected.keys() - seen_hits.keys())
    overlap = defaultdict(Counter)
    for k in never_ids:
        for status in sorted(failures[k]):
            overlap[status].update(sorted(failures[k]))
    return dict(
        diagnostic_only=True,
        generations=count,
        scenarios=len(pairs),
        **partition(expected),
        never_case_ids=never_ids,
        never_failure_overlap={k: dict(v) for k, v in overlap.items()},
        by_stratum={s: partition([k for k in expected if k.endswith("_" + s)]) for s in STRATA},
        adjacent=adjacent,
    )


def latency(rows):
    """Summed worker seconds and upper-tail contribution, separate from elapsed time."""
    observed = []
    for row in rows:
        outcome = _outcome(row)
        value = row.get("wall_s")
        if type(value) not in (float, int) or not isfinite(value) or value < 0:
            raise ValueError("invalid wall_s")
        observed.append((float(value), outcome))
    if not observed:
        raise ValueError("empty timings")
    observed.sort(key=lambda t: -t[0])
    seconds = [x for x, _ in observed]
    tail = observed[: ceil(len(seconds) / 100)]
    total = fsum(seconds)
    p50, p95, p99 = np.percentile(seconds, [50, 95, 99]).tolist()
    return dict(
        n=len(seconds),
        worker_seconds=total,
        p50=p50,
        p95=p95,
        p99=p99,
        maximum=seconds[0],
        slowest_n=len(tail),
        slowest_outcomes=dict(Counter(k for _, k in tail)),
        slowest_fraction=fsum(x for x, _ in tail) / total if total else None,
    )


def crossed_panel(target_ids, disturbance_ids, *, excluded_ids, n_targets, n_disturbances, seed):
    """Freeze anonymous diagnostic pairs before seeing any outcomes.

    Supply a complete exclusion registry of identifiers from all earlier
    splits and reserved sets. Callers must separately verify parameter identity.
    This function accepts only identifiers, never scored rows or model output.
    """

    def pool(seq):
        if isinstance(seq, (str, bytes, dict)):
            raise ValueError("pass an identifier collection")
        values = sorted(_identifier(v) for v in seq)
        if not values or len(values) != len(set(values)):
            raise ValueError("empty or duplicate identifier pool")
        return values

    targets, disturbances, excluded = map(pool, (target_ids, disturbance_ids, excluded_ids))
    if set(targets) & set(disturbances) or set(excluded).intersection(targets + disturbances):
        raise ValueError("panel identifiers overlap")
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid panel seed")

    def draw(namespace, values, n):
        if type(n) is not int or not 2 <= n <= len(values):
            raise ValueError("a crossed panel requires at least two levels on each axis")
        return sorted(values, key=lambda x: content_hash([namespace, seed, x]))[:n]

    x = draw("target", targets, n_targets)
    y = draw("disturbance", disturbances, n_disturbances)
    pairs = [dict(target_id=t, disturbance_id=d) for t, d in product(x, y)]
    return dict(
        diagnostic_only=True,
        seed=seed,
        pool_sha256=content_hash([targets, disturbances, excluded]),
        n_pairs=len(pairs),
        pairs=pairs,
        panel_sha256=content_hash(pairs),
    )
