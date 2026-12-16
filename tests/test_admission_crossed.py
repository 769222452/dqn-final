"""Only construct and verify sample ledgers. Never invoke a simulator or fitter."""

from collections import Counter, defaultdict
from copy import deepcopy

import pytest

from experiments.v4r.paired_admission_20261216 import cohorts
from target_rl import config
from target_rl.plan_identity import content_hash


@pytest.fixture(scope="module")
def cfg():
    return config.load(config.ROOT / "configs/v4r_decision_restart_s23.yaml")


@pytest.fixture(scope="module")
def crossed(cfg):
    return cohorts.build(cfg, 17, 3, crossed=True)


def coordinates(row):
    return [row["target"][key] for key in ("range_km", "speed_mps")]


def fit(batch, design):
    return [c for c in batch if c["case_id"][:-2] not in design["holdout"]]


def test_crossing_matches_fresh_scenarios_and_keeps_other_splits(cfg, crossed):
    fresh = cohorts.build(cfg, 17, 3)
    assert crossed["manifest"]["name"] == cohorts.CROSSED_NAME
    assert fresh["manifest"]["name"] == cohorts.NAME
    for k in ("holdout", "gate", "dev"):
        assert crossed[k] == fresh[k]
    assert crossed["train"][0] == fresh["train"][0]
    assert crossed["manifest"]["train"][0] == fresh["manifest"]["train"][0]
    for i in (1, 2):
        batch = crossed["train"][i]
        fitting = fit(batch, crossed)
        source = fit(fresh["train"][i], fresh)
        assert len(fitting) == len(source) == 600
        assert [r for r in batch if r["case_id"][:-2] in crossed["holdout"]] == [
            r for r in crossed["train"][0] if r["case_id"][:-2] in crossed["holdout"]
        ]
        assert [(r["case_id"], r["scenario"]) for r in fitting] == [
            (r["case_id"], r["scenario"]) for r in source
        ]
        assert len({r["case_id"] for r in batch}) == 800
        assert len({r["scenario_sha256"] for r in fitting}) == 300
        assert len({r["target_sha256"] for r in fitting}) == 300
        assert Counter(r["target_sha256"] for r in fitting) == Counter(
            {content_hash(coordinates(r)): 2 for r in source[:300]}
        )
        groups = defaultdict(list)
        for r in fitting:
            assert content_hash(r["scenario"]) == r["scenario_sha256"]
            assert content_hash(coordinates(r)) == r["target_sha256"]
            groups[r["cross_group_id"]].append(r)
        assert len(groups) == 150
        mixed = 0
        for group in groups.values():
            assert len(group) == 4
            assert len({r["scenario_id"] for r in group}) == 2
            assert len({r["target_id"] for r in group}) == 2
            for layer in "FM":
                a, b = (row for row in group if row["case_id"].endswith("_" + layer))
                assert a["target"] == b["target"] and a["target"] is not b["target"]
            mixed += len({r["scenario"]["dv"] < 0 for r in group}) == 2
        n_negative = sum(r["scenario"]["dv"] < 0 for r in fitting) // 2
        binding = crossed["manifest"]["train"][i]
        assert mixed == min(n_negative, 300 - n_negative) == binding["crossing"]["opposite_sign"]
        assert binding["crossing"]["same_sign"] == 150 - mixed
        assert binding["cases_sha256"] == content_hash(batch)


def test_prefix_and_reserved_ranges(cfg, crossed, monkeypatch):
    called = set()
    original = cohorts.scenario

    def watch(level, seed, cfg):
        called.add(seed)
        return original(level, seed, cfg)

    monkeypatch.setattr(cohorts, "scenario", watch)
    monkeypatch.setattr(cohorts.cells, "scenario", watch)
    shorter = cohorts.build(cfg, 17, 2, crossed=True)
    assert shorter["train"] == crossed["train"][:2]
    assert shorter["manifest"]["train"] == crossed["manifest"]["train"][:2]
    assert shorter["manifest"]["test_access"] is False
    assert len(called) == 400 + 400 + 300 + 400
    lo, hi = cohorts.RESERVED_TEST
    assert not any(lo <= n <= hi for n in called)
    peer = cohorts.build(cfg, 23, 2, crossed=True)
    cohorts.check_disjoint([crossed, peer], cohorts.diagnostic(cfg))
    with pytest.raises(ValueError, match="boolean"):
        cohorts.build(cfg, 17, 2, crossed=1)


@pytest.mark.parametrize("n_negative", [0, 1, 150, 299, 300])
def test_max_pairs_without_dropping_same_sign_and_zero(n_negative):
    rows = [
        {"scenario": {"seed": i, "dv": -1.0 if i < n_negative else 0.0}}
        for i in range(300)
        for _ in "FM"
    ]
    groups, receipt = cohorts._cross_groups(rows, 0)
    assert len(groups) == 300
    assert Counter(groups.values()) == Counter({i: 2 for i in range(150)})
    assert receipt["opposite_sign"] == min(n_negative, 300 - n_negative)
    assert cohorts._cross_groups(rows[::-1], 0) == (groups, receipt)


def test_crossed_design_cannot_masquerade_as_fresh(crossed):
    from experiments.v4r.paired_admission_20261216.contract import RULES, check_sampling

    mode = RULES["variants"]["crossed"]
    assert mode["refresh"] and mode["guard"]
    check_sampling(17, "crossed", crossed["manifest"])
    with pytest.raises(ValueError, match="schedule"):
        check_sampling(17, "fresh", crossed["manifest"])
    d = deepcopy(crossed)
    d["manifest"]["name"] = cohorts.NAME
    with pytest.raises(ValueError, match="schedule"):
        check_sampling(17, "crossed", d["manifest"])
    with pytest.raises(ValueError, match="variant mismatch"):
        cohorts.check_disjoint([d])
    d["manifest"]["name"] = cohorts.CROSSED_NAME
    d["manifest"]["train"][1]["crossing"]["opposite_sign"] -= 1
    with pytest.raises(ValueError, match="crossing identity"):
        cohorts.check_disjoint([d])


@pytest.mark.parametrize("source", ["dev", "gate", "original", "holdout", "other_group"])
def test_intended_repeats_do_not_allow_cross_split_collisions(crossed, source):
    d = deepcopy(crossed)
    batch = d["train"][1]
    rows = fit(batch, d)
    other = {
        "dev": d["dev"][0],
        "gate": d["gate"][0][0],
        "original": fit(d["train"][0], d)[0],
        "holdout": next(c for c in batch if c["case_id"][:-2] in d["holdout"]),
        "other_group": next(c for c in rows if c["cross_group_id"] != rows[0]["cross_group_id"]),
    }[source]
    for r in rows:
        if r["target_id"] == rows[0]["target_id"]:
            r["target"]["range_km"], r["target"]["speed_mps"] = coordinates(other)
            r["target_sha256"] = content_hash(coordinates(r))
    d["manifest"]["train"][1]["cases_sha256"] = content_hash(batch)
    with pytest.raises(ValueError, match="duplicate target"):
        cohorts.check_disjoint([d])


def test_partners_bound_to_actual_target_and_scenario(crossed):
    d = deepcopy(crossed)
    batch = d["train"][1]
    row = fit(batch, d)[0]
    row["target"]["range_km"] += 0.002
    binding = d["manifest"]["train"][1]
    with pytest.raises(ValueError, match="digest mismatch"):
        cohorts.check_disjoint([d])
    binding["cases_sha256"] = content_hash(batch)
    with pytest.raises(ValueError, match="crossed case identity"):
        cohorts.check_disjoint([d])
    row["target_sha256"] = content_hash(coordinates(row))
    binding["cases_sha256"] = content_hash(batch)
    with pytest.raises(ValueError, match="partners must share"):
        cohorts.check_disjoint([d])
