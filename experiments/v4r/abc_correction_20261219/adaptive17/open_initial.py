"""Optional joint nominal initial lift for the open curriculum only.

No simulation is initialized at import. Only nominal L0 endpoints and the requested
target enter this calculation. The ordinary online predictor still runs once.
"""
from functools import lru_cache
import math
import os


SPEC = dict(
    schema="adaptive17/open-initial/1",
    model="guided.nominal_map L0, plant=False, morph=True, w=0",
    grid="guided.ABS_CL, only adjacent successful full-duration endpoints",
    loss="squared normalized terminal range and speed error on the CL polyline",
    scale=dict(range_km=5., speed_mps=25.),
    cl_clip=[-.01, .12],
    max_adjustment=.005,
    tie_break=["smallest absolute change from chain._initial_cl", "lowest CL"],
    timing="before first ChainFlight._predict only",
)


@lru_cache(maxsize=1)
def nominal_reference():
    """Immutable (CL, range_km, speed_mps) rows for this process's frozen config."""
    from .contract import c
    from target_rl import guided as g
    from target_rl.scenario import Scenario, Target

    cfg = g.config.load()
    a = cfg["actions"]
    if (cfg != c.CFG or cfg["hit"] != SPEC["scale"] or a["cl_clip"] != SPEC["cl_clip"]
            or max(map(abs, a["cl_levels"])) != SPEC["max_adjustment"]
            or cfg["mission"]["duration_s"] != 1200 or cfg["mission"].get("end") == "speed"):
        raise ValueError("open initial lift contract changed")
    levels = tuple(g.ABS_CL)
    if not levels or levels != tuple(sorted(set(levels))) or not all(map(math.isfinite, levels)):
        raise ValueError("invalid nominal CL grid")
    nom = Scenario("L0", 0, 0., 0., 1., 1.)
    rows = []
    for cl in levels:
        e = g.F.TargetFlight(nom, Target("x", 0., 0.), True)
        e.plant = False
        e.advance(e.w["T"], g._hold(cl, 0.))
        if e.failed:
            continue
        row = (float(cl), float(e.range_km()), float(e.x[1]))
        if (not e.done or e.reason != "END" or abs(e.t - e.w["T"]) > 1e-6
                or not all(map(math.isfinite, row))):
            raise ValueError("invalid nominal flight endpoint")
        rows.append(row)
    if not rows or [(cl, d) for cl, d, _ in rows] != list(g.nominal_map()):
        raise ValueError("joint CL reference inconsistent with range-only nominal map")
    # All range-only anchors are convex combinations of these levels. Ensure that
    # any anchor in a gap between two disconnected segments has a valid neighbor.
    if any(levels.index(b[0]) != levels.index(a[0])+1 and
           b[0]-a[0] >= 2*SPEC["max_adjustment"] for a,b in zip(rows,rows[1:])):
        raise ValueError("nominal CL reference contains an uncovered gap")
    return tuple(rows)


def _project(distance, speed, anchor, rows, levels):
    """Project onto valid segments inside the trust interval, never over a failed CL."""
    if not all(map(math.isfinite, (distance, speed, anchor))):
        raise ValueError("nonfinite initial lift input")
    radius = SPEC["max_adjustment"]
    lo, hi = SPEC["cl_clip"]
    lo, hi = max(lo, anchor - radius), min(hi, anchor + radius)
    # Keep the absolute bound even if floating-point addition rounded outward.
    if anchor - lo > radius:
        lo = math.nextafter(lo, anchor)
    if hi - anchor > radius:
        hi = math.nextafter(hi, anchor)
    scale = SPEC["scale"]
    eligible = []
    prev = None
    positions = {val: i for i, val in enumerate(levels)}
    for cl, d, v in rows:
        x = (d - distance) / scale["range_km"]
        y = (v - speed) / scale["speed_mps"]
        if lo <= cl <= hi:
            eligible.append((x*x + y*y, abs(cl - anchor), cl))
        if prev is not None:
            c0, x0, y0 = prev
            left, right = max(c0, lo), min(cl, hi)
            if left <= right and positions[cl] == positions[c0] + 1:
                dx, dy = x - x0, y - y0
                length2 = dx*dx + dy*dy
                raw = anchor if length2 == 0. else c0 - (cl - c0)*(x0*dx + y0*dy)/length2
                choice = min(right, max(left, raw))
                u = (choice - c0) / (cl - c0)
                ex, ey = x0 + u*dx, y0 + u*dy
                eligible.append((ex*ex + ey*ey, abs(choice - anchor), choice))
        prev = cl, x, y
    if not eligible:
        raise ValueError("no valid nominal CL in bounded adjustment interval")
    return float(min(eligible)[2])


def initial_cl(target):
    """Shared initial reference for simulation and independent record verification."""
    from target_rl.chain import _initial_cl
    anchor = _initial_cl(target)
    if os.environ.get("ADAPTIVE17_OPEN") != "1":
        return anchor
    from target_rl.guided import ABS_CL
    return _project(target.range_km, target.speed_mps, anchor, nominal_reference(), ABS_CL)


def install():
    """Install once per open worker. Leave the original actor and chain modules intact."""
    if os.environ.get("ADAPTIVE17_OPEN") != "1":
        return
    from .contract import ca
    if getattr(ca.Flight, "_open_joint_initial", False):
        return
    nominal_reference()

    class JointInitialFlight(ca.Flight):
        _open_joint_initial = True

        def _predict(self):
            if self.npred == 0 and self.t == 0.:
                self.cl_t = initial_cl(self.target)
            return super()._predict()

    ca.Flight = JointInitialFlight
