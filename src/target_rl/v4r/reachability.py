"""Observable, optimistic necessary bounds for the frozen target-arrival task.

These diagnostics assume the existing unpowered spherical 3-DOF model,
nonnegative drag, and the configured minimum altitude throughout the remaining
flight. A negative margin proves that the corresponding terminal tolerance
cannot be met from this state. A nonnegative margin does not prove feasibility.
No future disturbance, predicted control action, or candidate geometry enters
the calculation. This module does not make control or certification decisions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class NecessaryMargins:
    """Positive margins mean only that these two loose bounds do not rule out a hit."""

    max_future_speed_mps: float
    max_terminal_range_km: float
    range_margin_km: float
    speed_margin_mps: float
    necessary_conditions_hold: bool


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def necessary_reachability_margins(
    *,
    t_s: float,
    altitude_m: float,
    speed_mps: float,
    range_km: float,
    target_range_km: float,
    target_speed_mps: float,
    config: Mapping,
) -> NecessaryMargins:
    """Return necessary range and speed margins in km and m/s.

    ``range_km`` is the observed downrange distance relative to the initial
    state, matching ``ChainFlight.range_km``. All other state inputs are current
    observables; the target and resolved configuration are known to the
    controller. The speed bound permits an instantaneous, lossless conversion
    of all remaining potential energy above the altitude floor. It therefore
    intentionally overestimates what a real flight can do.
    """
    values = {
        't_s': t_s,
        'altitude_m': altitude_m,
        'speed_mps': speed_mps,
        'range_km': range_km,
        'target_range_km': target_range_km,
        'target_speed_mps': target_speed_mps,
        'duration_s': config['mission']['duration_s'],
        'minimum_altitude_m': config['mission']['limits']['altitude_m'][0],
        'earth_radius_m': config['atmosphere']['R_earth'],
        'surface_gravity_mps2': config['atmosphere']['g0'],
        'range_tolerance_km': config['hit']['range_km'],
        'speed_tolerance_mps': config['hit']['speed_mps'],
    }
    v = {name: _finite_number(name, value) for name, value in values.items()}
    if v['duration_s'] <= 0 or not 0 <= v['t_s'] <= v['duration_s']:
        raise ValueError('time must lie within the positive mission duration')
    if v['earth_radius_m'] <= 0 or v['surface_gravity_mps2'] <= 0:
        raise ValueError('Earth radius and surface gravity must be positive')
    if v['minimum_altitude_m'] < 0 or v['altitude_m'] < v['minimum_altitude_m']:
        raise ValueError('altitude must respect the nonnegative configured floor')
    if v['speed_mps'] < 0 or v['target_speed_mps'] < 0:
        raise ValueError('current and target speeds must be nonnegative')
    if v['range_tolerance_km'] <= 0 or v['speed_tolerance_mps'] <= 0:
        raise ValueError('terminal tolerances must be positive')

    radius = v['earth_radius_m']
    try:
        mu = v['surface_gravity_mps2'] * radius * radius
        speed_sq = v['speed_mps'] ** 2 + 2.0 * mu * (
            1.0 / (radius + v['minimum_altitude_m'])
            - 1.0 / (radius + v['altitude_m'])
        )
    except OverflowError as exc:
        raise ValueError('energy bound must be finite') from exc
    if not math.isfinite(speed_sq):
        raise ValueError('energy bound must be finite')
    max_speed = math.sqrt(speed_sq)
    max_range = v['range_km'] + (v['duration_s'] - v['t_s']) * max_speed / 1000.0
    range_margin = max_range - (v['target_range_km'] - v['range_tolerance_km'])
    speed_margin = max_speed - (v['target_speed_mps'] - v['speed_tolerance_mps'])
    if not all(map(math.isfinite, (max_range, range_margin, speed_margin))):
        raise ValueError('reachability bound must be finite')
    return NecessaryMargins(
        max_future_speed_mps=max_speed,
        max_terminal_range_km=max_range,
        range_margin_km=range_margin,
        speed_margin_mps=speed_margin,
        necessary_conditions_hold=range_margin >= 0.0 and speed_margin >= 0.0,
    )
