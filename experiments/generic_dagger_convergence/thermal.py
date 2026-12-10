"""Independent vectorized single-zone temperature-control benchmark."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np


PARAMETERS = (
    'initial_temperature_c', 'outside_mean_c', 'conductance_kw_per_k',
    'hvac_power_kw', 'thermal_capacity_kwh_per_k', 'outside_amplitude_c',
    'weather_phase_rad', 'solar_peak_kw', 'occupancy_peak_kw', 'occupied_setpoint_c',
)
STRATIFIED = PARAMETERS[:4]
FEATURES = ('zone_c', 'outside_c', 'solar_kw', 'occupancy_kw', 'next_setpoint_c',
            'conductance_kw_per_k', 'thermal_capacity_kwh_per_k', 'hvac_power_kw',
            'previous_u', 'hour_sin', 'hour_cos', 'outside_amplitude_c')


def scenario_batch(count: int, seed: int, ranges: dict, prefix: str) -> dict:
    """Balanced 2^4 strata; sample every other parameter over its whole box."""
    if count <= 0 or count % 16:
        raise ValueError('scenario count must be a positive multiple of 16')
    rng = np.random.default_rng(seed)
    values = {key: [] for key in PARAMETERS}
    strata = []
    for cell in range(16):
        n = count // 16
        for j, key in enumerate(PARAMETERS):
            lo, hi = ranges[key]
            if j < 4:
                mid = (lo + hi) / 2.
                lower, upper = (mid, hi) if cell & (1 << j) else (lo, mid)
            else:
                lower, upper = lo, hi
            values[key].append(rng.uniform(lower, upper, n))
        strata.extend([cell] * n)
    order = rng.permutation(count)
    batch = {key: np.concatenate(parts)[order].astype(np.float64)
             for key, parts in values.items()}
    batch['stratum'] = np.asarray(strata, dtype=np.int16)[order]
    batch['case_id'] = np.asarray([f'{prefix}_{i:05d}' for i in range(count)])
    return batch


def batch_digest(batch: dict) -> str:
    rows = [{key: (batch[key][i].item() if hasattr(batch[key][i], 'item') else batch[key][i])
             for key in (*PARAMETERS, 'stratum', 'case_id')}
            for i in range(len(batch['case_id']))]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def weather(batch: dict, hour: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    radians = 2. * math.pi * (hour - 6.) / 24.
    outside = batch['outside_mean_c'] + batch['outside_amplitude_c'] * np.sin(
        radians + batch['weather_phase_rad'])
    daylight = max(0., math.sin(math.pi * (hour - 6.) / 12.))
    solar = batch['solar_peak_kw'] * daylight
    occupancy = batch['occupancy_peak_kw'] * float(7 <= hour % 24 < 19)
    setpoint = batch['occupied_setpoint_c'] - (0. if 7 <= hour % 24 < 19 else 2.)
    return outside, solar, occupancy, setpoint


def features(batch: dict, temperature: np.ndarray, previous_u: np.ndarray, hour: int) -> np.ndarray:
    outside, solar, occupancy, _ = weather(batch, hour)
    _, _, _, next_setpoint = weather(batch, hour + 1)
    n = len(temperature)
    return np.column_stack((temperature, outside, solar, occupancy, next_setpoint,
                            batch['conductance_kw_per_k'], batch['thermal_capacity_kwh_per_k'],
                            batch['hvac_power_kw'], previous_u,
                            np.full(n, math.sin(2. * math.pi * hour / 24.)),
                            np.full(n, math.cos(2. * math.pi * hour / 24.)),
                            batch['outside_amplitude_c'])).astype(np.float32)


def expert_action(batch: dict, feat: np.ndarray, weights: dict, dt: float) -> np.ndarray:
    temperature, outside, solar, occupancy, target, conductance, capacity, power, previous = (
        feat[:, i].astype(np.float64) for i in range(9))
    no_control = temperature + dt * (conductance * (outside - temperature) + solar + occupancy) / capacity
    authority = dt * power / capacity
    energy, slew = weights['energy_weight'], weights['slew_weight']
    return np.clip((authority * (target - no_control) + slew * previous) /
                   (authority * authority + energy + slew), -1., 1.)


def rollout(batch: dict, actor, protocol: dict, *, collect: bool = False) -> dict:
    """One complete day for every case; failed cases stay in every denominator."""
    n, steps = len(batch['case_id']), protocol['steps_per_day']
    dt = protocol['step_hours']
    temp = batch['initial_temperature_c'].copy()
    previous = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    temperatures = np.empty((n, steps + 1), dtype=np.float32)
    temperatures[:, 0] = temp
    actions = np.empty((n, steps), dtype=np.float32)
    costs = np.empty((n, steps), dtype=np.float32)
    states = np.empty((n, steps, len(FEATURES)), dtype=np.float32) if collect else None
    labels = np.empty((n, steps), dtype=np.float32) if collect else None
    valid = np.empty((n, steps), dtype=bool) if collect else None
    comfort_sum = np.zeros(n, dtype=np.float64)
    energy_sum = np.zeros(n, dtype=np.float64)
    for hour in range(steps):
        feat = features(batch, temp, previous, hour)
        teacher = expert_action(batch, feat, protocol['teacher'], dt)
        if actor == 'teacher':
            u = teacher
        elif actor == 'baseline':
            u = np.clip(protocol['baseline']['proportional_gain'] * (feat[:, 4] - temp), -1., 1.)
        else:
            u = np.asarray(actor(feat), dtype=np.float64).reshape(n)
        finite = np.isfinite(u) & np.isfinite(teacher)
        invalid = active & ~finite
        active[invalid] = False
        u = np.where(active, np.clip(u, -1., 1.), 0.)
        outside, solar, occupancy, target = weather(batch, hour)
        next_temp = temp + dt * (batch['conductance_kw_per_k'] * (outside - temp)
                                 + batch['hvac_power_kw'] * u + solar + occupancy) / batch['thermal_capacity_kwh_per_k']
        invalid = active & ~np.isfinite(next_temp)
        active[invalid] = False
        next_temp = np.where(active, next_temp, temp)
        error = next_temp - target
        step_cost = (error * error + protocol['teacher']['energy_weight'] * u * u
                     + protocol['teacher']['slew_weight'] * (u - previous) ** 2)
        step_cost = np.where(active, step_cost, 1e6)
        comfort_sum += np.where(active, error * error, 0.)
        energy_sum += np.where(active, u * u, 0.)
        temperatures[:, hour + 1] = next_temp
        actions[:, hour] = u
        costs[:, hour] = step_cost
        if collect:
            states[:, hour] = feat
            labels[:, hour] = np.where(np.isfinite(teacher), teacher, 0.)
            valid[:, hour] = active
        temp, previous = next_temp, u
    result = dict(cost=costs.mean(axis=1).astype(np.float64),
                  comfort_rmse_c=np.sqrt(comfort_sum / steps),
                  mean_squared_control=energy_sum / steps,
                  final_temperature_c=temp.copy(), failures=~active,
                  actions=actions, temperatures=temperatures)
    if collect:
        result.update(states=states, labels=labels, valid=valid)
    return result


def outcome_rows(batch: dict, result: dict) -> list[dict]:
    return [dict(case_id=str(batch['case_id'][i]), stratum=int(batch['stratum'][i]),
                 status='NUMERICAL_FAILURE' if result['failures'][i] else 'COMPLETED',
                 cost=float(result['cost'][i]), comfort_rmse_c=float(result['comfort_rmse_c'][i]),
                 mean_squared_control=float(result['mean_squared_control'][i]),
                 final_temperature_c=float(result['final_temperature_c'][i]))
            for i in range(len(batch['case_id']))]
