"""Unit and archived-case checks for optimistic necessary reachability bounds."""
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from target_rl.v4r.reachability import necessary_reachability_margins


CONFIG = {
    'atmosphere': {'R_earth': 6371000.0, 'g0': 9.80665},
    'mission': {'duration_s': 1200.0, 'limits': {'altitude_m': [20000.0, 80000.0]}},
    'hit': {'range_km': 5.0, 'speed_mps': 25.0},
}


def bound(**changes):
    args = dict(t_s=600.0, altitude_m=20000.0, speed_mps=1000.0,
                range_km=1000.0, target_range_km=1500.0,
                target_speed_mps=1000.0, config=CONFIG)
    args.update(changes)
    return necessary_reachability_margins(**args)


def test_at_altitude_floor_reduces_to_current_speed_and_remaining_time():
    result = bound()
    assert result.max_future_speed_mps == 1000.0
    assert result.max_terminal_range_km == 1600.0
    assert result.range_margin_km == 105.0
    assert result.speed_margin_mps == 25.0
    assert result.necessary_conditions_hold is True


def test_both_margins_are_negative_for_archived_v12_rejection():
    # Original development_v12/flights.jsonl, ld_90023_F, source 28b6f936.
    result = bound(t_s=1092.0, altitude_m=20039.101864205335,
                   speed_mps=1055.6608610167902,
                   range_km=1821.1265541735518,
                   target_range_km=2103.88, target_speed_mps=1159.608)
    assert result.max_future_speed_mps == pytest.approx(1056.0217672685294)
    assert result.range_margin_km == pytest.approx(-163.70309496144728)
    assert result.speed_margin_mps == pytest.approx(-78.58623273147055)
    assert result.necessary_conditions_hold is False


def test_tolerance_boundaries_and_mission_end():
    at_end = bound(t_s=1200.0, range_km=1495.0,
                   target_range_km=1500.0, target_speed_mps=1025.0)
    assert at_end.range_margin_km == 0.0
    assert at_end.speed_margin_mps == 0.0
    assert at_end.necessary_conditions_hold is True
    outside = bound(t_s=1200.0, range_km=1494.999,
                    target_range_km=1500.0, target_speed_mps=1025.0)
    assert outside.range_margin_km < 0.0
    assert outside.necessary_conditions_hold is False


@pytest.mark.parametrize('changes', [
    {'t_s': -1.0}, {'t_s': 1200.1}, {'t_s': float('nan')},
    {'altitude_m': 19999.0}, {'altitude_m': math.inf},
    {'speed_mps': -1.0}, {'target_speed_mps': math.inf},
    {'range_km': float('-inf')}, {'t_s': True}, {'t_s': '600'},
    {'speed_mps': 1e300},
])
def test_rejects_invalid_observed_state(changes):
    with pytest.raises(ValueError):
        bound(**changes)


def test_rejects_invalid_config_without_using_future_disturbance():
    bad = {**CONFIG, 'hit': {'range_km': 0.0, 'speed_mps': 25.0}}
    with pytest.raises(ValueError):
        bound(config=bad)
    assert set(CONFIG) == {'atmosphere', 'mission', 'hit'}
