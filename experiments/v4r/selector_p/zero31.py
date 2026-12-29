"""Isolated zero-tier hysteresis. The controller sets the mode before calling generate.

This follows early17.policy.generate with the same PCHIP, arithmetic order,
argmin and return fields. The only changed decision for a valid input is
the current-target retention threshold. Never use infeasible CDs (infinity)
to compute the span. The threshold does not affect the 8-second lock.
"""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator


def generate(db, start, mach, CL_des, current, weight, normal, eps):
    """Keep a feasible current target within eps times the equal-lift CD span."""
    if not math.isfinite(eps) or eps < 0.:
        raise ValueError('invalid zero-tier retention tolerance')
    orig = normal(mach, CL_des, current=current)
    if weight == 0 or db.level not in (None, 0.) or orig['geometry_index'] is None:
        return orig
    if not (db.fixed is None and 0. < weight <= .5 and start == 1262):
        raise ValueError('selector domain')
    alpha, cd, ok = db.equal_lift(mach, CL_des)
    ref_curve = PchipInterpolator(db.A, db.curves(mach, [start])[0, :, 1], extrapolate=False)
    score = np.full_like(cd, np.inf)
    score[ok] = (1 - weight)*cd[ok] + weight*ref_curve(alpha[ok])
    if not ok.any() or not np.isfinite(score[ok]).all():
        raise ValueError('empty or nonfinite equal-lift score')
    i = int(np.argmin(score))
    if current is not None and ok[current]:
        tolerance = 1.e-12
        if eps > 0.:
            feasible = cd[ok]
            span = float(feasible.max()) - float(feasible.min())
            tolerance = max(tolerance, eps * span)
        if abs(score[current] - score[i]) <= tolerance:
            i = int(current)
    cl, drag = db.coefficients_k(i, mach, alpha[i])
    return dict(status='MATCHED', geometry_index=i, geometry_id=db.ids[i], CL_des=float(CL_des),
                alpha_rad=float(alpha[i]), CL=cl, CD=drag, CL_abs_error=abs(cl-CL_des),
                feasible_count=int(ok.sum()), selection='REFERENCE_REGULARIZED',
                regularization=weight, nominal_index=int(orig['geometry_index']))
