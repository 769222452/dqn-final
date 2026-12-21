"""Panel invariants, using only frozen design inputs and no flight data."""
from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest

from return_study import cohorts as c


def xy(case):
    return case["target"]["range_km"], case["target"]["speed_mps"]


@pytest.mark.parametrize("profile, counts", [
    ("smoke", (10, 10, 10, 10)), ("full", (300, 100, 400, 400)),
])
def test_split_sizes_seeds_area_and_support(profile, counts):
    panels = c.make(profile)
    assert c.validate(panels, profile) is panels
    assert set(panels) == {"fit", "holdout", "dev", "gate"}
    assert c.sha(c.encode(panels)) == c.FROZEN[profile]
    geom = c.region(c.CFG)
    # Count distinct matching scenario IDs directly, without the generation bins.
    ref = [(float(row["D_km"]), float(row["V_mps"]), int(row["seed"]))
           for row in c._rows("B1_inventory.csv") if row["reference"] == "inside"]
    assert len(ref) == 700
    for role, n in zip(("fit", "holdout", "dev", "gate"), counts, strict=True):
        cases = panels[role]
        assert len(cases) == 2*n
        assert Counter(x["area"] for x in cases) == dict(M=n, F=n*3//5, X=n*2//5)
        assert Counter(x["support_band"] for x in cases) == dict(M=n, A=n//2, B=3*n//10, C=n//5)
        if profile == "full":
            assert Counter(x["area"]+x["b1_band"] for x in cases[1::2]) == {
                k: per*n//100 for k, per in dict(FA=30, FB=18, FC=12, XA=20, XB=12, XC=8).items()
            }
        coords = np.array(list(map(xy, cases)))
        fixed = c._inside_batch(geom["fixed_hull"], coords)
        morph = c._inside_batch(geom["morph_hull"], coords)
        assert np.where(fixed, "F", np.where(morph, "M", "X")).tolist() == [
            x["area"] for x in cases
        ]
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            seed = a["scenario"]["seed"]
            assert a["scenario"] == b["scenario"] == asdict(c.scenario("L2", seed, c.CFG))
            assert a["scenario_id"] == b["scenario_id"] == f"L2_{seed}"
            assert a["area"] == a["support_band"] == "M"
            assert b["area"] in {"F", "X"} and b["support_band"] == b["b1_band"]
            for slot, x in enumerate((a, b)):
                assert x["split"] == role and x["slot"] == slot
                assert x["case_id"].endswith(f"_{seed}_{slot}")
                d, v = xy(x)
                assert 1500 <= d <= 2700 and 1050 <= v <= 1850
                support = {sid for dx, vx, sid in ref if abs(dx-d) <= 5 and abs(vx-v) <= 25}
                assert x["reference_scenes"] == len(support)
                assert x["b1_band"] == "CBA"[min(2, len(support))]
        # End points of the target window are intentionally retained, even in smoke.
        high_short = [x for x in cases if xy(x)[0] < 2000 and xy(x)[1] >= 1400]
        low_long = [x for x in cases if xy(x)[0] >= 2200 and xy(x)[1] < 1200]
        assert any(x["area"] == "X" and x["b1_band"] == "C" for x in high_short)
        if profile == "full":
            assert any(x["area"] == "X" and x["b1_band"] == "C" for x in low_long)


def test_no_overlap_even_between_profiles():
    cases = [a for profile in ("full", "smoke") for rows in c.make(profile).values() for a in rows]
    scenes = Counter(a["scenario"]["seed"] for a in cases)
    assert set(scenes.values()) == {2}
    assert len(set(map(xy, cases))) == len(cases)
    assert len({a["case_id"] for a in cases}) == len(cases)
    assert {a["scenario"]["level"] for a in cases} == {"L2"}
    for row in c._rows("mixed.csv"):
        assert int(row["seed"]) not in scenes
    assert set(scenes).isdisjoint(range(16121640, 16121648))


def test_integrity_rejects_any_mutation_and_cache_isolation():
    frozen = c.make()
    for field, value in (
        ("slot", False), ("stream", 17.0), ("scenario_id", "L2_140000"),
        ("reference_scenes", -1), ("area", "F"), ("split", "holdout"),
    ):
        changed = c.make()
        changed["fit"][0][field] = value
        with pytest.raises(ValueError, match="identity mismatch"):
            c.validate(changed)
    for mutate in (
        lambda d: d["dev"].pop(),
        lambda d: d["gate"].reverse(),
        lambda d: d.update(test=[]),
        lambda d: d["dev"][0]["target"].update(speed_mps=1250.0),
        lambda d: d["holdout"][1]["scenario"].update(dv=float("nan")),
        lambda d: d["dev"].__setitem__(slice(0, 2), d["gate"][:2]),
    ):
        changed = c.make()
        mutate(changed)
        with pytest.raises(ValueError):
            c.validate(changed)
    assert c.validate(c.make()) == frozen
    with pytest.raises(ValueError, match="profile"):
        c.make("test")
    with pytest.raises(ValueError, match="identity mismatch"):
        c.validate(frozen, "full")


def test_input_reverification_even_on_cache_hit(monkeypatch):
    panel = c.make()
    real = c.file_sha256
    monkeypatch.setattr(c, "file_sha256", lambda p: "tampered" if p.name == "mixed.csv" else real(p))
    with pytest.raises(ValueError, match="mixed.csv"):
        c.validate(panel)


def test_inclusive_box_and_distinct_reference_scenes():
    bins = {199: [(1995., 1200., 3)], 200: [(2005., 1250., 3), (2005., 1250.01, 4)],
            201: []}
    assert c._support(2000., 1225., bins) == ("B", 1)
    bins[200].append((2005., 1225., 4))
    assert c._support(2000., 1225., bins) == ("A", 2)
    assert c._support(2000., 1500., bins) == ("C", 0)
