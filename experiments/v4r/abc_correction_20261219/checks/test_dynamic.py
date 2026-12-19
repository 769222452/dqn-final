"""Simulate stragglers and interrupted jobs without consuming flight compute."""

import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch  # noqa: F401
from app import batches as b, dynamic, runner


def cases(group):
    return [dict(case_id=f"{group}_{j}", scenario_id=f"{group}_{j // 2}") for j in range(4)]


@pytest.mark.parametrize("n,arms", [(1, ["morph"]), (2, ["fixed", "morph"]), (3, ["morph"])])
def test_no_panel_barrier_and_distinct_admission_inputs(tmp_path, monkeypatch, n, arms):
    models = {arm: dict(sha256=f"new_{arm}") for arm in arms}
    parents = {arm: (dict(sha256=f"old_{arm}") if n > 1 else None) for arm in arms}
    dev, gate = cases("d"), cases("g") if n > 1 else None
    counters = dict(running=0, peak=0)
    seen = []
    lock = Lock()
    free = Event()
    name = f"development_v{n:02d}"

    def pool(max_workers, **kw):
        return ThreadPoolExecutor(max_workers=max_workers)

    def prepare(root, meta, stage, method, block, model):
        return [(root.name, str(root / stage), method, x, "bound", model["sha256"]) for x in block]

    def run(item):
        arm, folder, _, case, _, digest = item
        key = (arm, Path(folder).name, case["case_id"])
        with lock:
            seen.append(key)
            counters["running"] += 1
            counters["peak"] = max(counters["peak"], counters["running"])
        if key == (arms[0], name, "d_0"):
            assert free.wait(5), "later independent stages never started"
        if (n > 1 and key[1].startswith("candidate")) or (n == 1 and key[2] == "d_3"):
            free.set()
        b.atom(Path(folder) / "records" / (key[2] + ".json.gz"), b"example")
        with lock:
            counters["running"] -= 1
        return arm, dict(case_id=key[2], controller=dict(policy_sha256=digest))

    completed = {}

    def recovered(items):
        # One authenticated partial result may not be dispatched again.
        a, path, _, case, _, digest = items[2]
        key = case["case_id"]
        b.atom(Path(path) / "records" / (key + ".json.gz"), b"preserved")
        return {key: dict(case_id=key, controller=dict(policy_sha256=digest))}, items[:2] + items[3:]

    def seal(folder, tasks, rows):
        assert len(rows) == len(tasks) == 4
        assert [r["case_id"] for r in rows] == [t[3]["case_id"] for t in tasks]
        completed[folder] = rows

    monkeypatch.setattr(dynamic, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(b, "prepare", prepare)
    monkeypatch.setattr(b, "work", run)
    monkeypatch.setattr(b, "_recover_partial", recovered)
    monkeypatch.setattr(b, "_seal_batch", seal)
    monkeypatch.setattr(b, "read_rows", lambda root, stage, *a: completed[root / stage])
    rows, pair = dynamic.evaluate(tmp_path, dict(workers=2), n, dev, gate, parents, models)
    assert len(seen) == len(set(seen)) == len(arms) * 3 * (3 if n > 1 else 1)
    assert free.is_set() and counters["peak"] <= 2
    assert all(not key[-1].endswith("_2") for key in seen)
    assert set(rows) == set(arms)
    for arm in arms:
        assert rows[arm][0]["controller"]["policy_sha256"] == models[arm]["sha256"]
        if n > 1:
            assert pair[0][arm][0]["controller"]["policy_sha256"] == parents[arm]["sha256"]
            assert pair[1][arm][0]["controller"]["policy_sha256"] == models[arm]["sha256"]
        else:
            assert pair is None


@pytest.mark.parametrize("fault", ["overlap", "missing_parent", "incorrect_stage", "wrong_arm"])
def test_no_dispatched_work_on_bad_design(tmp_path, fault, monkeypatch):
    dev = cases("dev")
    gate = dev if fault == "overlap" else cases("gate")
    meta = {"workers": 2}
    parents = dict(morph=None if fault == "missing_parent" else {"sha256": "P"})
    current = {"fixed" if fault == "wrong_arm" else "morph": dict(sha256="C")}
    if fault == "incorrect_stage":
        meta["diagnostic"] = {}
    monkeypatch.setattr(dynamic, "mixed", lambda *a: pytest.fail("dispatched invalid work"))
    with pytest.raises(ValueError):
        dynamic.evaluate(tmp_path, meta, 2, dev, gate, parents, current)


def test_no_repeat_on_bad_cached_binding(tmp_path, monkeypatch):
    folder = tmp_path / "morph" / "diagnostic" / "records"
    folder.mkdir(parents=True)
    (folder / "cached.json.gz").write_bytes(b"unbound")
    with pytest.raises(ValueError, match="missing original binding"):
        dynamic.mixed(tmp_path, dict(workers=1), "x", {"diagnostic": (cases("d"), {"morph": 1})})


def test_independent_gate_only_and_safety_veto(tmp_path, monkeypatch):
    from app import cohorts

    gate = cohorts.panel("gate02")[:40]

    def row(d, hit):
        return dict(
            case_id=d["case_id"],
            scenario_id=d["scenario_id"],
            stratum=str(d["slot"]),
            hit=hit,
            G=float(hit),
            failure_category="COMPLETED_HIT" if hit else "COMPLETED_MISS",
        )

    old = [row(x, False) for x in gate]
    candidate = [row(x, True) for x in gate]
    candidate[-1].update(hit=False, G=-4.0, failure_category="PHYSICAL_CONSTRAINT_VIOLATION")
    for role in ("parent", "candidate"):
        b.save(tmp_path / "morph" / (role + "_v02") / "index.json", dict(role=role))
    verdict = runner.admit(
        tmp_path,
        dict(variant="anchored", id="sim"),
        2,
        {"morph": {"sha256": "C"}},
        {"morph": {"sha256": "P"}},
        {"morph": 1},
        gate,
        ({"morph": old}, {"morph": candidate}),
    )["morph"]
    assert verdict["action"] == "RETAIN_PARENT" and verdict["next_sha256"] == "P"
    assert "PHYSICAL_CONSTRAINT_VIOLATION_INCREASED" in verdict["score"]["reasons"]
