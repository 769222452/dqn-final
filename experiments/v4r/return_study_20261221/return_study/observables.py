"""Read-only, pre-decision diagnostics for the frozen V4R morphing chain.

The five requests share the frozen policy's requested morph level. Their
first CL preferences describe only the current three-second decision.
Certification, lift projection, morph lock and actual motion are observed
separately by the real execution chain. Even equal preferences stay distinct.
"""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np


STATE_NAMES = [
    "t_s", "phase", "plan_age_s", "height_m", "speed_mps", "gamma_rad",
    "mach_headroom", "q_ratio", "lift_estimate", "drag_estimate",
    "range_remaining_km", "speed_excess_mps", "prediction_dD_km", "prediction_dV_mps",
    "prediction_age_s", "prediction_complete", "cl_previous_target", "previous_w",
    "requested_w", "transition_locked", "transition_remaining_s", "guard", "floor_raise",
    "base_delta_cl", "base_desired", "base_first_cl",
    "range_prediction_margin_km", "speed_prediction_margin_mps", "required_mean_range_rate_mps",
    "retained_q_0", "retained_q_1", "retained_q_2", "retained_w_0", "retained_w_1", "retained_w_2",
]
FEATURE_NAMES = STATE_NAMES + [
    "delta_cl", "cl_target", "raw_cl", "guarded", "clipped", "desired", "first_cl",
    "first_gap", "delta_target_vs_base", "delta_desired_vs_base", "delta_first_vs_base",
    "same_first_as_base", "level_index",
]


def _headroom(env, distance, speed):
    """Loose necessary terminal conditions. Positive slack is not proof of feasibility.

    Under the continuous, unpowered positive-drag model V²/2 - mu/(R+h)
    cannot increase. Drop all future drag and allow descent to the altitude
    floor for the upper bound. Reverse the bound using the full height band
    and minimum qualifying terminal speed for the lower bound. Keep the
    historical diagnostic's outward rounding. No action is masked.
    """
    w = env.w
    atm, limits = w["model"].atm, w["limits"]
    h, v = env.x[:2]
    r, mu = atm.R_earth, atm.g0 * atm.R_earth**2
    h_min, h_max = limits.h
    duration = w["T"] - env.t
    # In the frozen 20–80 km atmosphere the lowest sound speed occurs at
    # 80 km. The projection bounds assume a nonreversing flight path.
    if (h_min, h_max) != (20000., 80000.) or max(map(abs, limits.g)) >= math.pi / 2:
        raise ValueError("unverified altitude or flight-path limits for energy diagnostics")
    proj_lo = math.floor(1000 * math.cos(max(map(abs, limits.g))) * r / (r + h_max)) / 1000
    proj_hi = math.ceil(1000 * r / (r + h_min)) / 1000
    mach_floor = math.floor(10 * limits.mach[0] * atm.speed_of_sound(h_max)) / 10
    lower_terminal = max(0., speed - w["hit"]["speed_mps"])
    potential_span = 2 * mu * (1 / (r + h_min) - 1 / (r + h_max))
    v_floor = max(limits.v[0], mach_floor, math.sqrt(max(0., lower_terminal**2 - potential_span)))
    v_cap = math.sqrt((v + .001)**2 + 2 * mu * (1 / (r + h_min) - 1 / (r + h + .01)))
    tol = w["hit"]["range_km"]
    return dict(
        range_upper_slack_km=float(duration * proj_hi * v_cap / 1000 - distance + tol),
        range_lower_slack_km=float(distance + tol - duration * proj_lo * v_floor / 1000),
        speed_upper_slack_mps=float(v_cap - lower_terminal),
    )


def _guards(env, q, lift):
    """Same order of operations as ChainFlight.desired_cl, prior to clipping."""
    w = env.w
    p = w["prot"]
    k = min(max(lift, .7), 1.3) if p.get("use_lift_estimate") else 1.
    eq = w["model"].level_cl(env.x, q) / k
    gamma_term = p["kg"] * env.x[2]
    guard = eq * (1 + p["kp"] * (q / (p["q_ratio"] * w["qmax"]) - 1)) - gamma_term
    buf = p.get("floor_buffer_m", 0.)
    h0 = w["limits"].h[0] + buf
    floor = None
    if buf > 0 and env.x[0] < h0:
        floor = eq * (1 + p.get("floor_gain", 2.) * (h0 - env.x[0]) / buf) - gamma_term
    return float(guard), None if floor is None else float(floor)


def _grid():
    # A live RecordedChainFlight already owns this runtime. Only read its CL
    # action grid. The environment in core may belong to a different fork.
    from target_rl.chain import core

    return np.asarray(core(False)["env"].cl_actions, dtype=float)


def observe(env, base_action, *, retained):
    """Call after the frozen actor has decided, before executing env.step.

    retained is the six-dimensional plan the actor keeps in memory, prior
    to its per-step cap. All actions and feature rows use baseline-first order.
    """
    if env.done or not env.morph or env.phys or not 0 <= env.t < env.w["T"]:
        raise ValueError("expected an active V4R morphing student")
    w = env.w
    levels, morph = w["cl_levels"], w["w_levels"]
    if len(levels) != 5 or len(morph) != 6:
        raise ValueError("unexpected action space")
    if (isinstance(base_action, bool) or not isinstance(base_action, Integral)
            or not 0 <= base_action < len(levels) * len(morph)):
        raise ValueError("invalid encoded base action")
    plan = np.asarray(retained, dtype=float)
    if plan.shape != (6,) or not np.isfinite(plan).all():
        raise ValueError("expected six finite retained plan parameters")
    # Same level-major indexing as target_rl.flight.encode/decode.
    i0, iw = divmod(int(base_action), len(morph))
    indices = [i0] + [i for i in range(len(levels)) if i != i0]
    actions = [i * len(morph) + iw for i in indices]
    grid = _grid()
    if grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all():
        raise ValueError("invalid certification grid")
    h, v, gamma = env.x[:3]
    kl, kd = env.est.values
    q = env.q()  # Current measured dynamic pressure used by the original guard.
    guard, floor = _guards(env, q, kl)
    lower = guard if floor is None else max(guard, floor)
    tr = env.chain_state["transition"]
    locked = bool(tr.active(env.t))
    remaining = tr.started + tr.duration - env.t if locked else 0.
    target = env.target
    distance = target.range_km - env.range_km()
    slack = _headroom(env, distance, target.speed_mps)
    lo, hi = w["cl_clip"]
    diagnostics = []
    for i in indices:
        cl = float(np.clip(env.cl_t + levels[i], lo, hi))
        raw = float(cl - env.kg * gamma)
        desired = float(min(max(raw, lower, lo), hi))
        # Certification uses argsort on biased preferences. Plain nearest
        # CL can differ even slightly away from the midpoint.
        pref = -np.abs(grid - desired) - 1e-6 * np.arange(grid.size)
        first, second = np.argsort(-pref)[:2]
        diagnostics.append(dict(
            cl_target=cl, raw=raw, guard=guard, floor=floor, protected=bool(lower > raw),
            clipped=bool(desired != max(raw, lower)), desired=desired,
            first_index=int(first), first_cl=float(grid[first]),
            first_gap=float(pref[first] - pref[second]), requested_w=float(morph[iw]),
            locked=locked, transition_remaining_s=float(remaining), **slack,
        ))
    base = diagnostics[0]
    state = [
        env.t, int(env.t >= 400.) + int(env.t >= 800.), env.t % 48., h, v, gamma,
        v / w["model"].atm.speed_of_sound(h) - w["limits"].mach[0], q / w["qmax"], kl, kd,
        distance, v - target.speed_mps, env.pred[0] - target.range_km, env.pred[1] - target.speed_mps,
        env.t - env.last_pred_t, env.pred_valid, env.cl_t, env.w_cur,
        morph[iw], locked, remaining, guard, lower - guard, levels[i0], base["desired"], base["first_cl"],
        w["hit"]["range_km"]-abs(env.pred[0]-target.range_km),
        w["hit"]["speed_mps"]-abs(env.pred[1]-target.speed_mps), distance*1000./(w["T"]-env.t),
        *plan,
    ]
    features = []
    for i, d in zip(indices, diagnostics, strict=True):
        feat = [*state, levels[i], d["cl_target"], d["raw"], d["protected"], d["clipped"],
                d["desired"], d["first_cl"], d["first_gap"], d["cl_target"] - base["cl_target"],
                d["desired"] - base["desired"], d["first_cl"] - base["first_cl"],
                d["first_index"] == base["first_index"], i]
        features.append(list(map(float, feat)))
    if len(features[0]) != len(FEATURE_NAMES) or not np.isfinite(features).all() or (
        floor is not None and not math.isfinite(floor)
    ):
        raise ValueError("invalid online observation")
    return dict(actions=actions, levels=indices, features=features, diagnostics=diagnostics)
