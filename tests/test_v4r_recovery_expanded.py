"""Guards for the separate full-cohort recovery experiment."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _driver(directory):
    path = ROOT / 'experiments' / 'v4r' / directory / 'driver.py'
    spec = spec_from_file_location(directory, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_budget_is_separate_from_frozen_pilot():
    old = _driver('recovery_20261211')
    new = _driver('recovery_expanded_20261211')
    assert old.INITIAL_CERTIFIED_SUFFIX_BUDGET == 20
    assert len(new.FROZEN_SELECTED_CASES) == len(set(new.FROZEN_SELECTED_CASES)) == 24
    assert new.INITIAL_CERTIFIED_SUFFIX_BUDGET == 24 * 3 * 7 == 504
    assert new.CODE_PATHS[0] != old.CODE_PATHS[0]


def test_disk_guard_blocks_certified_flight_before_space_is_exhausted(monkeypatch, tmp_path):
    driver = _driver('recovery_expanded_20261211')
    limit = driver.MIN_FREE_BYTES + driver.FLIGHT_HEADROOM_BYTES
    monkeypatch.setattr(driver.shutil, 'disk_usage',
                        lambda _: SimpleNamespace(free=limit - 1))
    with pytest.raises(OSError, match='Insufficient free disk'):
        driver._ensure_output_space(tmp_path)
    monkeypatch.setattr(driver.shutil, 'disk_usage',
                        lambda _: SimpleNamespace(free=limit))
    driver._ensure_output_space(tmp_path)
