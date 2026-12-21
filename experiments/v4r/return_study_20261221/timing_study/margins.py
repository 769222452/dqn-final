"""Post-commit Mach lower-bound evidence for a caller-selected task cohort.

The nominal audit starts from the measured state at each transaction. Its
minimum over a flight combines local 3 s predictions, not a nominal open-loop
flight. In audit_controls, "actual" still denotes a nominal integration.
"""
from __future__ import annotations

import math

import numpy as np

from return_study.records import require


MACH_FLOOR = 3.5  # Lower bound of the frozen F8D2000B Mach grid.
VIOLATION = -1e-7  # Same strict comparison as target_rl.plan_evidence.


def _margin(rollout, *, dt, truth, start, commands):
    from certified_flight.diagnostics import MARGIN_NAMES
    from target_rl.plan_evidence import SAMPLE_NAMES

    n = round(3 / dt)
    samples = np.asarray(rollout["samples"], dtype=float)
    margins = np.asarray(rollout["margins"], dtype=float)
    require(rollout.get("truth", False) is truth and rollout["valid"]
            and rollout["dt"] == dt and samples.shape == (len(SAMPLE_NAMES), 5*n)
            and margins.shape == (len(MARGIN_NAMES),)
            and np.isfinite(samples).all() and np.isfinite(margins).all(),
            "invalid Mach audit grid or plant")
    require(np.array_equal(samples[:4, 0], start)
            and np.array_equal(rollout["alpha"], np.repeat(commands, n // 6)),
            "nominal and truth start or controls differ")
    # Include all four RK stages and the endpoint. min_margin also spans
    # other constraints and cannot be used to recover Mach headroom.
    lower = float(margins[MARGIN_NAMES.index("mach_lower")])
    minimum = float(samples[SAMPLE_NAMES.index("Mach")].min())
    require(math.isclose(lower, minimum - MACH_FLOOR, abs_tol=1e-12, rel_tol=0.)
            and (truth or lower >= VIOLATION), "inconsistent Mach lower margin")
    return lower


def step_mach(record):
    """Extract the two nominal audits and the flown margin for one transaction."""
    execution = record["execution"]
    if execution is None:
        return None  # Refused probes cannot contribute to a flown minimum.
    audit = record["execution_nominal_audit"]
    require(audit and audit["valid"], "committed step lacks valid nominal audit")
    commands = np.asarray(execution["info"]["plant"]["alpha"], dtype=float)
    require(commands.shape == (6,) and np.isfinite(commands).all(), "invalid commands")
    start = record["before"]["x"]
    dense = _margin(audit["dense"], dt=.1, truth=False, start=start, commands=commands)
    actual = _margin(audit["actual"], dt=.5, truth=False, start=start, commands=commands)
    truth = _margin(execution["truth_rollout"], dt=.5, truth=True,
                    start=start, commands=commands)
    return dict(nominal_dense=dense, nominal_actual=actual,
                nominal=min(dense, actual), truth=truth)


def summarize_mach(transactions, evidence_stats=None):
    """Compare independent minima and matched intervals. Times are step starts."""
    paired = []
    for tx in transactions:
        m = tx["mach"]
        if m is None:
            require(tx.get("CL_raw") is None, "missing Mach evidence on committed step")
            continue
        require(all(type(m[k]) in (int, float) and math.isfinite(m[k])
                    for k in ("nominal_dense", "nominal_actual", "nominal", "truth"))
                and m["nominal"] == min(m["nominal_dense"], m["nominal_actual"])
                and m["nominal"] >= VIOLATION, "invalid recorded Mach margins")
        paired.append(dict(t=tx["t"], **m))
    if evidence_stats is not None:
        stats = evidence_stats
        minimum = min((m["truth"] for m in paired), default=None)
        extrema = stats["quantity_extrema"].get("Mach")
        require(stats["committed_steps"] == len(paired)
                and stats["minimum_margins"].get("mach_lower") == minimum
                and ((minimum is None and extrema is None)
                     or (minimum is not None and extrema and math.isclose(
                         extrema[0] - MACH_FLOOR, minimum, abs_tol=1e-12, rel_tol=0.))),
                "Mach evidence differs from flight statistics")
    if not paired:
        return dict(n_committed=0, nominal_min=None, nominal_dense_min=None,
                    nominal_actual_min=None, truth_min=None, nominal_step_s=None,
                    truth_step_s=None, truth_minus_nominal=None,
                    nominal_at_truth_step=None, truth_minus_nominal_at_truth_step=None,
                    truth_minus_actual_at_truth_step=None, truth_violation=None)

    nominal = min(paired, key=lambda m: m["nominal"])
    flown = min(paired, key=lambda m: m["truth"])
    low = flown["truth"]
    return dict(
        n_committed=len(paired), nominal_min=nominal["nominal"], truth_min=low,
        nominal_dense_min=min(m["nominal_dense"] for m in paired),
        nominal_actual_min=min(m["nominal_actual"] for m in paired),
        nominal_step_s=nominal["t"], truth_step_s=flown["t"],
        truth_minus_nominal=low - nominal["nominal"],
        nominal_at_truth_step=flown["nominal"],
        truth_minus_nominal_at_truth_step=low - flown["nominal"],
        truth_minus_actual_at_truth_step=low - flown["nominal_actual"],
        truth_violation=low < VIOLATION,
    )
