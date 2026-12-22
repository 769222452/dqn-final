"""Core selection, disturbance pairing and the two-window expansion rule."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch  # noqa: F401
from app import core_pilot as core


@pytest.fixture(scope="module")
def design():
    pool, base, chosen = core.coordinates()
    panels = {k: core.make_cases(base if k == "witness" else chosen, k)
              for k in ("witness", "visit", "confirm")}
    return pool, base, chosen, panels


def test_coordinates_from_training_witnesses_only(design):
    pool, base, chosen, _ = design
    history = core.read(core.cohorts.I / "core_history.json")
    by_key = {x["key"]: (x["D"], x["V"]) for x in base}
    assert len(base) == len(by_key) == 30
    assert all(x in pool["train"] for x in base)
    counts, seen = Counter(), defaultdict(set)
    for x in history["evidence"]:
        assert (x["D"], x["V"]) == by_key[x["key"]]
        assert x["source"] in {"39738006", "39752422"}
        assert x["seed"] not in seen[x["key"]]
        seen[x["key"]].add(x["seed"])
        counts[x["key"]] += int(x["hit"])
    assert set(seen) == set(by_key)
    assert all(len(fields) == 8 for fields in seen.values())
    assert dict(counts) == history["hits"]
    assert len(chosen) == 5
    assert {x["key"] for x in chosen} == {k for k in counts if counts[k] >= 7}


def test_fresh_disturbances_and_exact_pairing(design):
    pool, base, chosen, panels = design
    proof = pool["protocol"]
    assert proof["scenario_collisions"] == 0
    lo, hi = proof["scenario_range_inclusive"]
    blocked = {s + i for s in core.d.S.values() for i in range(60)}
    blocked.update(x["seed"] for x in core.read(core.cohorts.I / "core_history.json")["evidence"])
    blocked.update(core.seedset(core.teacher_model()))
    ids = set()
    for stage, rows in panels.items():
        targets = base if stage == "witness" else chosen
        assert rows == core.make_cases(targets, stage)
        assert len(rows) == 120
        fields = defaultdict(list)
        for x in rows:
            assert x["case_id"] not in ids
            ids.add(x["case_id"])
            assert x["scenario"]["level"] == "L2"
            fields[x["scenario"]["seed"]].append(x)
        assert len(fields) == 60 and set(fields).isdisjoint(blocked)
        assert lo <= min(fields) <= max(fields) <= hi
        blocked.update(fields)
        for a, b in fields.values():
            assert (a["slot"], b["slot"]) == (0, 1)
            assert a["scenario"] == b["scenario"]
            assert a["target"]["range_km"] != b["target"]["range_km"] or (
                a["target"]["speed_mps"] != b["target"]["speed_mps"])
        count = Counter((r["target"]["range_km"], r["target"]["speed_mps"]) for r in rows)
        assert count == {core.d.key_xy(t): 120 // len(targets) for t in targets}
    with pytest.raises(ValueError, match="wrong target count"):
        core.make_cases(base, "visit")


def _responses(design, losses=((2, 1, 1, 1, 1), (1, 2, 1, 1, 1))):
    _, _, targets, panels = design
    rows = []
    for j, per_target in enumerate(losses):
        remaining = dict(zip(map(core.d.key_xy, targets), per_target, strict=True))
        for case in panels["confirm"][60 * j:60 * (j + 1)]:
            x = case["target"]
            xy = x["range_km"], x["speed_mps"]
            hit = remaining[xy] == 0
            if not hit:
                remaining[xy] -= 1
            rows.append(dict(case_id=case["case_id"], seed=case["scenario"]["seed"],
                             target_range_km=xy[0], target_speed_mps=xy[1], hit=hit,
                             t_end=1200, physical_violation=False,
                             dD_km=-5.0 if hit else -5.1, dV_mps=25.0,
                             failure_category="COMPLETED_HIT" if hit else "COMPLETED_MISS"))
        assert not any(remaining.values())
    return rows


def test_both_windows_pass_at_exact_boundary(design):
    decision = core.gate(_responses(design), design[2])
    assert decision["passed"]
    assert len(decision["windows"]) == 2
    for window in decision["windows"]:
        assert window["total"] == 54 and min(window["by_target"].values()) == 10
        assert not window["reasons"]


@pytest.mark.parametrize("bad,reason", [((2, 2, 1, 1, 1), "TOTAL"),
                                        ((3, 0, 0, 0, 0), "WEAK_TARGET")])
@pytest.mark.parametrize("j", [0, 1])
def test_good_window_cannot_compensate_for_bad_window(design, bad, reason, j):
    losses = [(0,) * 5, (0,) * 5]
    losses[j] = bad
    result = core.gate(_responses(design, losses), design[2])
    assert not result["passed"]
    assert result["windows"][j]["reasons"] == [reason]
    assert not result["windows"][1 - j]["reasons"]


@pytest.mark.parametrize("category", ["CERTIFICATION_REJECTED", "PHYSICAL_CONSTRAINT_VIOLATION",
                                      "EXECUTION_REJECTED", "NUMERICAL_FAILURE"])
def test_safety_failure_veto_even_at_hit_threshold(design, category):
    rows = _responses(design)
    miss = next(x for x in rows if not x["hit"])
    miss.update(failure_category=category, physical_violation=category=="PHYSICAL_CONSTRAINT_VIOLATION",
                t_end=1110)
    result = core.gate(rows, design[2])
    assert not result["passed"]
    assert result["windows"][0]["reasons"] == ["SAFETY_OR_INCOMPLETE"]


def test_gate_rejects_missing_duplicated_and_inconsistent_evidence(design):
    rows = _responses(design)
    with pytest.raises(ValueError, match="denominator"):
        core.gate(rows[:-1], design[2])
    with pytest.raises(ValueError, match="denominator"):
        core.gate(rows[:-1] + [rows[0]], design[2])
    overlap = [dict(x) for x in rows]
    for x in overlap[60:62]:
        x["seed"] = overlap[0]["seed"]
    with pytest.raises(ValueError, match="overlap"):
        core.gate(overlap, design[2])
    next(x for x in rows if x["hit"])["dV_mps"] = 25.001
    with pytest.raises(ValueError, match="hit mismatch"):
        core.gate(rows, design[2])


def test_real_legacy_actor_and_teacher_batch_bindings(design, tmp_path):
    cases = design[3]["witness"]
    legacy = core.read(core.BASE / "evidence/legacy/morph/policy_v08.json")
    meta = dict(id="fixture", teacher=core.teacher_model()["sha256"], design=dict(name=core.NAME),
                seed=17, test_access=False)
    for name, policy, expected in (("round_00", None, core.LABEL), ("frozen_v8", legacy, core.NET)):
        m, method, rows, actor = core.batch(meta, "witness", name, cases, policy)
        assert method == expected and rows == cases and actor is policy
        core.validate_actor(m, name, cases, policy)
        assert m["core_batch"]["cases_sha256"] == core.content_hash(cases)
        with pytest.raises(ValueError, match="binding"):
            core.validate_actor(dict(m, test_access=True), name, cases, policy)
        with pytest.raises(ValueError, match="unregistered cohort"):
            core.b.prepare(tmp_path / "morph", m, name, method, cases[::-1], policy)
    unexpected, _, _, _ = core.batch(meta, "witness", "frozen_v1", cases, legacy)
    with pytest.raises(ValueError, match="unexpected source"):
        core.validate_actor(unexpected, "frozen_v1", cases, legacy)
    teacher, _, _, _ = core.batch(meta, "witness", "round_00", cases, legacy)
    with pytest.raises(ValueError, match="binding"):
        core.validate_actor(teacher, "round_00", cases, legacy)
    for key, offset in [("fit_cases", 2), ("holdout_scenarios", 1)]:
        seed = int(legacy[key][0].rsplit("_", offset)[1])
        leaked = [dict(cases[0], scenario=dict(cases[0]["scenario"], seed=seed))] + cases[1:]
        m, _, _, _ = core.batch(meta, "witness", "frozen_v8", leaked, legacy)
        with pytest.raises(ValueError, match="actor leak"):
            core.validate_actor(m, "frozen_v8", leaked, legacy)
