"""Checks for the isolated full-flight experiment and fixed-geometry factor."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/conference_evidence"))

from certified_flight.aero import AeroDatabase
from prepare_runtime import verify_assets
from run_experiment import GROUPS, START, make_plan, runtime


def test_pinned_2091_assets_and_model_task_match():
    identity = verify_assets(ROOT)
    assert identity["geometry_count"] == 2091
    assert identity["start_geometry"] == START


def test_fixed_generator_restricts_selection_without_changing_aero_table():
    directory = ROOT / "data/geometry_f8d2000b"
    full = AeroDatabase(directory)
    fixed = AeroDatabase(directory, allowed_ids=[START])
    assert full.ids == fixed.ids
    assert full.generate(8., .05)["geometry_id"] != START
    out = fixed.generate(8., .05)
    assert out["geometry_id"] == START
    assert out["feasible_count"] == 1


def test_plan_has_complete_paired_factors_and_seven_independent_seeds():
    pilot = make_plan("pilot")
    full = make_plan("full")
    assert len(pilot["cases"]) == 5
    assert len(full["cases"]) == 21 * (3 + 7 + 7)
    assert len({c["case_id"] for c in full["cases"]}) == len(full["cases"])
    for scenario in range(21):
        rows = [c for c in full["cases"] if c["scenario_id"] == f"h3_{scenario:02d}"]
        assert {c["group"] for c in rows} == set(GROUPS)
        assert len({(c["offset_h_m"], c["offset_V_mps"]) for c in rows}) == 1
        for group in ("D", "E"):
            assert len({c["training_seed"] for c in rows if c["group"] == group}) == 7


def test_runtime_retains_protections_and_sets_only_declared_factors():
    configs = {group: runtime(dict(spec, group=group)) for group, spec in GROUPS.items()}
    for group, cfg in configs.items():
        p, s = cfg["physical"], cfg["safety_options"]
        assert p["snapshot"] == "data/geometry_f8d2000b"
        assert p["start_geometry"] == START
        assert p["transition"]["duration_s"] == 8.
        assert p.get("allowed_geometry_ids") == ([START] if GROUPS[group]["fixed"] else None)
        assert p["primary_controller"] == GROUPS[group]["primary"]
        assert s["lookahead_enabled"] and s["lookahead_horizon_s"] == 30.
        assert p["ocp"]["audit_dt_s"] == .1
        assert cfg["ood_physics_fallback"]
