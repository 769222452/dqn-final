"""Blind manifest checks. These tests do not import any simulation or training runner."""

from copy import deepcopy

import numpy as np
import pytest

from experiments.v4r.paired_admission_20261216 import cohorts
from target_rl import config
from target_rl.plan_identity import content_hash
from target_rl.v4r.contracts import _inside_batch, region


@pytest.fixture(scope="module")
def cfg():
    return config.load(config.ROOT / "configs/v4r_decision_restart_s23.yaml")


@pytest.fixture(scope="module")
def design(cfg):
    return cohorts.build(cfg, 17, 3)


def pairs(batch):
    return {c["case_id"].rsplit("_", 1)[0] for c in batch}


def test_seed17_legacy_batches_and_fresh_budget(cfg, design):
    manifest = design["manifest"]
    assert manifest["train"][0]["cases_sha256"] == (
        "4d8ba028b2c887bebbfbb9e154c1f191b8508e9db7729e786b9040496dc91407"
    )
    assert manifest["dev"]["cases_sha256"] == (
        "4ec5b60887e7febcab25895c2ec79ea5a6a6d0466344549da207f1dab2152626"
    )
    t0, t1, t2 = design["train"]
    assert len(t0) * 3 == sum(map(len, design["train"])) == 2400
    initial = sorted(pairs(t0))
    held = set(np.random.default_rng(17).choice(initial, 100, replace=False))
    assert set(design["holdout"]) == held
    assert pairs(t0) & pairs(t1) == pairs(t2) & pairs(t0) == pairs(t1) & pairs(t2) == held
    assert len(pairs(t0) | pairs(t1) | pairs(t2)) == 1000
    for batch in [t1, t2]:
        assert [c for c in batch if c["case_id"][:-2] in held] == [
            c for c in t0 if c["case_id"][:-2] in held
        ]
    r = region(cfg)
    for batch in [t1, *design["gate"], cohorts.diagnostic(cfg)]:
        points = np.array([[c["target"]["range_km"], c["target"]["speed_mps"]] for c in batch])
        fixed = _inside_batch(r["fixed_hull"], points)
        morph = _inside_batch(r["morph_hull"], points)
        labels = np.array([c["case_id"].endswith("_F") for c in batch])
        assert labels.sum() == 400
        assert np.array_equal(fixed, labels) and morph[~labels].all()


def test_increasing_rounds_does_not_redraw_or_open_tests(cfg, design, monkeypatch):
    seen = []
    original = cohorts.scenario

    def spy(level, seed, cfg):
        seen.append(seed)
        return original(level, seed, cfg)

    monkeypatch.setattr(cohorts, "scenario", spy)
    monkeypatch.setattr(cohorts.cells, "scenario", spy)
    small = cohorts.build(cfg, 17, 2)
    assert small["train"] == design["train"][:2]
    assert small["gate"] == design["gate"][:1]
    assert small["dev"] == design["dev"]
    assert small["manifest"]["test_access"] is False
    diag = cohorts.diagnostic(cfg)
    assert not set(seen) & set(range(cohorts.RESERVED_TEST[0], cohorts.RESERVED_TEST[1] + 1))
    assert len(seen) == 400 + 400 + 300 + 400 + 400
    cohorts.check_disjoint([design], diag)
    with pytest.raises(ValueError, match="unexpected seeds"):
        cohorts.check_disjoint([design], design["dev"])


def test_shared_gate_across_seeds(cfg, design):
    peer = cohorts.build(cfg, 23, 3)
    assert peer["gate"] == design["gate"]
    assert peer["dev"] == design["dev"]
    cohorts.check_disjoint([design, peer], cohorts.diagnostic(cfg))
    peer["gate"][0][0]["target"]["range_km"] += 0.001
    peer["manifest"]["gate"][0]["cases_sha256"] = content_hash(peer["gate"][0])
    with pytest.raises(ValueError, match="shared evaluation"):
        cohorts.check_disjoint([design, peer])


def test_changed_holdout_and_duplicate_target_are_rejected(design):
    bad = deepcopy(design)
    block = bad["train"][1]
    held = next(c for c in block if c["case_id"][:-2] in design["holdout"])
    held["target"]["range_km"] += 0.001
    with pytest.raises(ValueError, match="digest"):
        cohorts.check_disjoint([bad])
    bad["manifest"]["train"][1]["cases_sha256"] = content_hash(block)
    with pytest.raises(ValueError, match="held scenario"):
        cohorts.check_disjoint([bad])
    bad = deepcopy(design)
    gate = bad["gate"][1]
    gate[0]["target"].update({k: bad["dev"][0]["target"][k] for k in ["range_km", "speed_mps"]})
    bad["manifest"]["gate"][1]["cases_sha256"] = content_hash(gate)
    with pytest.raises(ValueError, match="duplicate target"):
        cohorts.check_disjoint([bad])


@pytest.mark.parametrize("seed,rounds", [(42, 3), (17.0, 2), (17, True), (17, 0), (17, 31)])
def test_unknown_schedule(cfg, seed, rounds):
    with pytest.raises(ValueError):
        cohorts.build(cfg, seed, rounds)


def test_configured_overlap_rejected_before_draw(cfg):
    copy = deepcopy(cfg)
    copy["v4r"]["splits"]["test"] = [cohorts.GATE_START, cohorts.GATE_START + 1]
    with pytest.raises(ValueError, match="namespace overlaps"):
        cohorts.build(copy, 17, 2)
