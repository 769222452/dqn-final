"""Guards for the separate full-cohort recovery experiment."""
import json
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


@pytest.mark.parametrize("pairs_present", [1, 2])
def test_baseline_violations_have_independent_denominators(tmp_path, monkeypatch, pairs_present):
    driver = _driver('recovery_expanded_20261211')
    manifest = dict(id="test", certified_suffix_budget=3,
                    selected=[dict(case=dict(case_id="ld_1_F"), historical_hit=False)])
    folder = tmp_path / "cases/ld_1_F"
    folder.mkdir(parents=True)
    monkeypatch.setattr(driver, "_open", lambda *_: (tmp_path, manifest, None))
    for check in ("_check_parent", "_check_screen", "_check_pair", "_check_baseline"):
        monkeypatch.setattr(driver, check, lambda record, *_: record)

    def write(name, **data):
        (folder / name).write_text(json.dumps(data), encoding="utf8")

    baseline = dict(failure_category="PHYSICAL_CONSTRAINT_VIOLATION", wall_s=2., hit=False,
                    G=-4., reason="TRUTH_VIOLATION", t_end=96., range_km=100., V_end=1000.,
                    n_switches=1, min_margin=-0.1)
    write("parent.json", parent=baseline, snapshots={"48": {}}, reached_times=[48],
          checkpoint_reachability={})
    write("baseline_48.json", result=baseline)
    write("screen_48.json", candidate_plans=[[1], [2]])
    for i in range(pairs_present):
        write(f"pair_48_{i:02d}.json", candidate=baseline, baseline=baseline, advantage=0.,
              rescued=False, lost=False)
    summary = driver.summarize(tmp_path)
    assert summary["safety"]["baseline_physical_violations"] == 1
    assert summary["safety"]["baseline_cases_with_physical_violation"] == 1
    assert summary["safety"]["pairs_with_baseline_physical_violation"] == pairs_present
    assert summary["per_case"][0]["stage"] == (
        "EXPANDED_PAIRS_RECORDED" if pairs_present == 2 else "PARTIAL_DIAGNOSTIC")
    assert (summary["stage"] == "EXPANDED_PAIRS_RECORDED") == (pairs_present == 2)


def test_genuinely_unreached_and_rejected_checkpoint():
    from experiments.v4r.recovery_expanded_20261211.record_integrity import Timeline, check_snapshots
    timeline = Timeline(48)
    row = dict(kind="decision", before=dict(t=48, x=[1.], chain_state={}), execution=None,
               t_end=48, x_end=[1.], status_reason="NOT_CERTIFIED")
    timeline.observe(row)
    result = dict(t_end=48, reason="NOT_CERTIFIED", failure_category="CERTIFICATION_REJECTED",
                  hit=False, evidence_stats=dict(attempted_steps=1, committed_steps=0))
    timeline.finish(48, result)
    parent = dict(snapshots={"48": dict(flight=dict(attributes=dict(t=48, done=False)))},
                  requested_times=[48, 384], reached_times=[48])
    check_snapshots(parent, [48, 384], timeline.starts)
    with pytest.raises(ValueError, match="terminal"):
        timeline.finish(48, dict(result, failure_category="COMPLETED_MISS"))
    with pytest.raises(ValueError, match="terminal"):
        timeline.finish(48, dict(result, hit=True))
    with pytest.raises(ValueError, match="duplicate"):
        timeline.observe(row)
