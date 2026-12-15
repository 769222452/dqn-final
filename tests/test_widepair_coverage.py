"""Synthetic tests of the coverage audit. No result archives required."""
import importlib.util

import pytest

from target_rl import config


path = config.ROOT / "experiments/v4r/paired_review_20261215/coverage_audit.py"
spec = importlib.util.spec_from_file_location("coverage_audit", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.fixture
def box(monkeypatch):
    rect = [[0, 0], [20, 0], [20, 40], [0, 40]]
    region = dict(region=rect, morph_hull=rect, fixed_hull=[[0, 0], [6, 0], [6, 40], [0, 40]])
    monkeypatch.setattr(audit, "_region", lambda _: region)
    return {"v4r": {"region_file": "example"}, "targets": {"v2": {"scale": [2, 4], "margin": 1}}}


@pytest.mark.parametrize("x,y,expected", [
    (2, 4, "F"), (6, 20, "F"), (6.001, 20, "M"), (18, 36, "M"),
    (2, 3.999, "outside"), (18.001, 20, "outside"), (-3, 20, "outside"),
])
def test_training_zone_inclusive_margin_and_fixed_boundary(box, x, y, expected):
    case = {"target": {"range_km": x, "speed_mps": y}, "zone": "untrusted"}
    assert audit.training_zone(case, box) == expected


def test_training_zone_invalid(box):
    with pytest.raises(ValueError, match="coordinates"):
        audit.training_zone({"target": {"range_km": float("nan"), "speed_mps": 20}}, box)


def test_geometry_matches_normalized_polygon_area(box):
    stats = audit.support_geometry(box)
    assert stats["M_area_fraction_of_support"] == pytest.approx(.75)
    assert stats["support_fraction_of_historical_morph_hull"] == pytest.approx(.64)


def test_original_region_regression():
    cfg = config.load(config.ROOT / "configs/v4r_decision_restart_s23.yaml")
    stats = audit.support_geometry(cfg)
    assert stats["M_area_fraction_of_support"] == pytest.approx(.0005371789469)
    assert stats["M_sampling_fraction"] == .5


def test_selection_tie_breaks():
    def row(seed, generation, hits, score):
        return dict(seed=str(seed), generation=str(generation), development_hits=str(hits),
                    development_mean_G=str(score))
    winner = row(17, 3, 100, .8)
    candidates = [row(1, 1, 99, .9), row(1, 1, 100, .7), row(1, 10, 100, .8),
                  row(41, 3, 100, .8), winner]
    assert audit._winner(candidates) == winner


def test_cluster_resampling_and_mismatched_records():
    def row(scenario, stratum, hit):
        return dict(scenario_id=scenario, stratum=stratum, target_range_km=1,
                    target_speed_mps=2, hit=hit)
    fixed = {f"{n}{s}": row(n, s, s == "M") for n in [1, 2] for s in "FM"}
    morph = {f"{n}{s}": row(n, s, s == "F") for n in [1, 2] for s in "FM"}
    stats = audit.paired_development(fixed, morph, 17, 200)
    assert stats["paired"] == dict(both=0, fixed_only=2, morph_only=2, neither=0)
    assert stats["descriptive_95pct"] == [0., 0.]
    with pytest.raises(ValueError, match="incomplete scenario"):
        audit.paired_development({"1M": fixed["1M"]}, {"1M": morph["1M"]}, 17, 10)
    morph["1M"]["target_speed_mps"] += 1
    with pytest.raises(ValueError, match="unpaired"):
        audit.paired_development(fixed, morph, 17, 10)


def test_optional_split_is_disjoint_and_deterministic():
    groups = {"A": range(10), "B": range(10, 20)}
    sample = audit.diagnostic_split(groups, 3, [11, 23])
    assert sample == audit.diagnostic_split({"B": range(19, 9, -1), "A": range(10)}, 3, [11, 23])
    assert len({i for split in sample.values() for ids in split.values() for i in ids}) == 12
    with pytest.raises(ValueError, match="duplicate"):
        audit.diagnostic_split({"A": [1, 2], "B": [2, 3]}, 1, [11, 23])
    with pytest.raises(ValueError, match="undersized"):
        audit.diagnostic_split(groups, 6, [11, 23])
