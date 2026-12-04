"""A whitelist of quantities available to the V4R actor at a macro boundary."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from target_rl.chain import core


NAMES_UNITS = (
    ("altitude", "m"),
    ("speed", "m/s"),
    ("flight_path_angle", "rad"),
    ("remaining_time", "s"),
    ("range_to_go", "km"),
    ("speed_error", "m/s"),
    ("target_range", "km"),
    ("target_speed", "m/s"),
    ("dynamic_pressure", "Pa"),
    ("density_measured", "kg/m^3"),
    ("density_ratio_previous", "1"),
    ("lift_estimate", "1"),
    ("drag_estimate", "1"),
    ("estimate_valid", "0_or_1"),
    ("CL_target", "1"),
    ("alpha", "rad"),
    ("previous_CL_request", "1"),
    ("previous_CL_actual", "1"),
    ("requested_morph_level", "1"),
    ("source_CL_nominal", "1"),
    ("source_CD_nominal", "1"),
    ("target_CL_nominal", "1"),
    ("target_CD_nominal", "1"),
    ("descriptor_valid", "0_or_1"),
    ("transition_fraction", "1"),
    ("transition_remaining", "s"),
    ("predicted_range_error", "km"),
    ("predicted_speed_error", "m/s"),
    ("prediction_valid", "0_or_1"),
    ("prediction_age", "s"),
)


PC_NAMES_UNITS = tuple(("pc_plan_"+name, "1") for name in ("r0","r1","r2","w0","w1","w2")) + (
    ("pc_plan_valid", "0_or_1"), ("pc_replan_remaining", "s"))


def names_units(cfg=None):
    if cfg is None:
        from target_rl import config
        cfg = config.load()
    return NAMES_UNITS + (PC_NAMES_UNITS if cfg.get('v4r',{}).get('terminal_guard') else ())


def pc_values(state, t):
    """Controller-owned current plan, never hidden future truth or terminal labels."""
    if state is None:
        return (.8,.8,.8,0.,0.,0.,0.,0.)
    u = tuple(map(float,state['joint']['u']))
    if len(u)!=6 or not np.isfinite(u).all():
        raise ValueError('Invalid observable PC plan')
    return u+(1.,max(0.,float(state['joint']['next_cycle'])-float(t)))


@dataclass(frozen=True)
class Observation:
    values: tuple[float, ...]
    layout: tuple = NAMES_UNITS

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.layout)

    def as_dict(self) -> dict:
        return {name: value for (name, _), value in zip(self.layout, self.values)}


def observe(env) -> Observation:
    """Read the measured state and known actuator geometry without advancing it."""
    if env.done:
        raise ValueError("The actor has no decision after termination")
    x = env.x
    state = env.chain_state
    transition = state["transition"]
    db = core(env.phys)["env"].db
    mach = x[1] / env.w["model"].atm.speed_of_sound(x[0])
    alpha = float(state["alpha"])
    descriptor_valid = db.M[0] <= mach <= db.M[-1] and db.A[0] <= alpha <= db.A[-1]
    if descriptor_valid:
        source = db.coefficients_k(transition.source, mach, alpha)
        target = db.coefficients_k(transition.target, mach, alpha)
    else:
        source = target = (0.0, 0.0)
    lift, drag = env.est.values
    estimate_valid = math.isfinite(lift) and math.isfinite(drag)
    if not estimate_valid:
        lift = drag = 1.0
    values = (
        x[0], x[1], x[2], env.w["T"] - env.t,
        env.target.range_km - env.range_km(), x[1] - env.target.speed_mps,
        env.target.range_km, env.target.speed_mps,
        env.q(), env.w["model"].atm.density(x[0]) * env.k_rho(),
        env.rho_prev, lift, drag, float(estimate_valid),
        env.cl_t, alpha,
        state["previous_cl_cmd"], state["previous_cl_actual"],
        env.w_cur, *source, *target, float(descriptor_valid),
        transition.fraction(env.t), max(transition.started + transition.duration - env.t, 0.0)
        if transition.active(env.t) else 0.0,
        env.pred[0] - env.target.range_km, env.pred[1] - env.target.speed_mps,
        float(env.pred_valid), env.t - env.last_pred_t,
    )
    layout = names_units()
    if len(layout) > len(NAMES_UNITS):
        values += pc_values(getattr(env, '_v4r_pc_state', None), env.t)
    if len(values) != len(layout) or not np.isfinite(values).all():
        raise ValueError("V4R observation has missing or nonfinite measurements")
    return Observation(tuple(map(float, values)), layout)
