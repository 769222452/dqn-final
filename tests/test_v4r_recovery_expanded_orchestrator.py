"""The operations wrapper must not carry certified-flight globals between stages."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _wrapper(monkeypatch):
    # Test the operations wrapper without importing or running any physics.
    stub = ModuleType('driver')
    stub._open = lambda _: None
    monkeypatch.setitem(sys.modules, 'driver', stub)
    path = ROOT / 'experiments/v4r/recovery_expanded_20261211/run_all.py'
    spec = spec_from_file_location('v4r_expanded_operations', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_each_stage_is_a_fresh_process(monkeypatch, tmp_path):
    wrapper = _wrapper(monkeypatch)
    driver = tmp_path / 'fake_driver.py'
    driver.write_text('''import json, os, sys
stage = sys.argv[3]
if stage == "parent":
    os.environ["CF_RUNTIME"] = "child_mutation"
if stage == "pair":
    print("controlled child failure", file=sys.stderr)
    sys.exit(7)
print(json.dumps({"stage": stage, "case_id": sys.argv[5],
                  "cf_runtime": os.environ.get("CF_RUNTIME")}))
''', encoding='utf-8')
    monkeypatch.setattr(wrapper, 'DRIVER', driver)
    monkeypatch.setattr(wrapper, 'REPO_ROOT', tmp_path)
    monkeypatch.delenv('CF_RUNTIME', raising=False)
    first = wrapper._stage(tmp_path, 'parent', 'ld_1_F')
    second = wrapper._stage(tmp_path, 'screen', 'ld_1_F')
    assert first['cf_runtime'] == 'child_mutation'
    assert second['cf_runtime'] is None
    assert os.environ.get('CF_RUNTIME') is None
    with pytest.raises(RuntimeError, match='pair driver exited 7.*controlled child failure'):
        wrapper._stage(tmp_path, 'pair', 'ld_1_F', max_new=21)
