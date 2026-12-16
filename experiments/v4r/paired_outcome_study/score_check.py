"""Historical score sensitivity. A visit pair is not a same-state intervention."""
from itertools import combinations
import math


def _cmp(a, b):
    if math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        return 0
    return int(a > b) - int(a < b)


def score_summary(archive, cases):
    """Mirror the two legacy score orderings on already observed normal results."""
    def proxy(row):
        return math.hypot(row[3], row[4]/10.)

    if len(cases) != len(set(cases)):
        raise ValueError("duplicate case")
    rows = []
    for case in sorted(cases):
        complete = [r[case] for r in archive.m[1:] if r[case][1] in ("COMPLETED_HIT","COMPLETED_MISS")]
        total = valid = reversed_pairs = 0
        for x, y in combinations(complete, 2):
            order = _cmp(proxy(x), proxy(y)) * _cmp(y[2], x[2])
            total += 1
            valid += int(order != 0)
            reversed_pairs += int(order < 0)
        disagreement = None
        if complete:
            best = min(complete, key=proxy)
            disagreement = _cmp(best[2], max(r[2] for r in complete)) < 0
        rows.append(dict(case=case, complete=len(complete), total=total, nontied=valid,
                         reversals=reversed_pairs, best_differs=disagreement))
    return dict(cases=len(rows), no_completed=sum(not r["complete"] for r in rows),
                **{k:sum(r[k] for r in rows) for k in ("total", "nontied", "reversals")},
                affected=sum(r["reversals"] > 0 for r in rows),
                best_differs=sum(r["best_differs"] is True for r in rows),
                interpretation="retrospective_visits_only", details=rows)
