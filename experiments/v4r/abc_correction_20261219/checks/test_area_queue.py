"""Run real batch binding and recovery with synthetic flights in one serial worker."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import launch  # noqa: F401
from app import area_queue as q, batches as b
from target_rl import chain


def panels(name="development_v01", workers=1):
    cases = []
    for slot in (0, 1):
        cid = f"trial_45_{slot}"
        cases.append(dict(
            case_id=cid, scenario_id="L2_45", scenario=dict(level="L2", seed=45), slot=slot,
            target=dict(name=cid, range_km=1600 + slot, speed_mps=1270),
        ))
    entry = dict(n=2, cases_sha256=b.content_hash(cases))
    result = {}
    for route in ("wide", "grow"):
        meta = dict(
            workers=workers, id=route, seed=17, teacher="T", variant="balanced",
            design=dict(rounds=2, train=[entry], dev=entry, gate=[entry]),
        )
        model = None if name == "round_00" else dict(
            sha256=route + name, fit_identity=dict(experiment=route),
            seed=17, drag_model=dict(sha256="T"), fit_cases=[],
        )
        method = b.LABEL if name.startswith("round_") else b.NET
        result[route, name] = meta, method, cases, model
    return result


@pytest.fixture
def observed(monkeypatch):
    calls = SimpleNamespace(pools=[], flights=[])

    def pool(max_workers, mp_context, initializer, initargs):
        assert mp_context.get_start_method() == "spawn"
        calls.pools.append(max_workers)
        # A single worker must switch between routes with identical batch names.
        return ThreadPoolExecutor(max_workers=1, initializer=initializer, initargs=initargs)

    def fly(case, method, model, morph):
        assert morph
        controller = dict(kind=method)
        if model is not None:
            controller["policy_sha256"] = model["sha256"]
        calls.flights.append((controller.get("policy_sha256"), case["case_id"]))
        return dict(row=dict(
            case_id=case["case_id"], method=method, controller=controller, hit=False, G=0,
            t_end=1200, failure_category="COMPLETED_MISS", n_switches=0, wall_s=1,
        ))

    monkeypatch.setattr(q, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(b, "active", {}, raising=False)
    monkeypatch.setattr(b, "runtime", lambda: None)
    monkeypatch.setattr(b.dual, "verify", lambda model: model)
    monkeypatch.setattr(b, "teacher_model", lambda: dict(sha256="T", fit_cases=[]))
    monkeypatch.setattr(chain, "core", lambda _: dict(certifier=SimpleNamespace(cache={})))
    monkeypatch.setattr(b, "fly", fly)
    monkeypatch.setattr(b, "validate_record", lambda *args: None)
    monkeypatch.setattr(b.audit, "audit_rows", lambda *args, **kwargs: None)
    monkeypatch.setattr(b.audit, "require_valid", lambda *args, **kwargs: None)
    return calls


def test_interleave_and_verify(tmp_path, observed):
    jobs = panels()
    rows = q.run(tmp_path, "eval", jobs)
    assert observed.pools == [1]
    assert observed.flights == [
        (route + "development_v01", f"trial_45_{slot}")
        for slot in (0, 1) for route in ("wide", "grow")
    ]
    assert set(b.active) == set(jobs)
    for key, seq in rows.items():
        assert [r["case_id"] for r in seq] == ["trial_45_0", "trial_45_1"]
        assert all(r["controller"]["policy_sha256"] == jobs[key][3]["sha256"] for r in seq)
    assert b.read(tmp_path / "progress.json")["returned"] == 4
    before = (tmp_path / "events.jsonl").read_bytes()
    assert q.run(tmp_path, "eval", jobs, verify=True) == rows
    assert (tmp_path / "events.jsonl").read_bytes() == before
    assert q.run(tmp_path, "eval", jobs) == rows
    assert observed.pools == [1]
    assert b.read(tmp_path / "progress.json")["initial"]["reused"] == 4


def test_partial_and_unindexed_recovery(tmp_path, observed):
    name = "round_00"
    jobs = panels(name)
    b.init_worker(dict.fromkeys(jobs))
    for key, (meta, method, cases, model) in jobs.items():
        base = tmp_path / key[0] / "morph"
        items = b.prepare(base, meta, name, method, cases, model)
        first = q._work(key, items[0])[1]
        if key[0] == "grow":
            second = q._work(key, items[1])[1]
            b.atom(base / name / "flights.jsonl", b"".join(b.encode(r) + b"\n" for r in (first, second)))
    with pytest.raises(FileNotFoundError):
        q.run(tmp_path, "teacher", jobs, verify=True)
    assert not observed.pools and len(observed.flights) == 3
    result = q.run(tmp_path, "teacher", jobs)
    assert len(observed.flights) == 4 and observed.flights[-1] == (None, "trial_45_1")
    assert b.read(tmp_path / "progress.json")["initial"]["reused"] == 3
    assert q.run(tmp_path, "teacher", jobs, verify=True) == result


def test_one_pool_for_all_roles_and_stale_binding(tmp_path, observed):
    jobs = {k: v for name in ("parent_v02", "candidate_v02", "development_v02")
            for k, v in panels(name, workers=96).items()}
    assert set(q.run(tmp_path, "combined", jobs)) == set(jobs)
    assert observed.pools == [12] and len(observed.flights) == 12
    jobs["wide", "parent_v02"] = jobs["grow", "parent_v02"]
    with pytest.raises(ValueError, match="existing record differs"):
        q.run(tmp_path, "combined", jobs)
    assert observed.pools == [12]


def test_refuse_unbound_cache_and_oversubscription(tmp_path, observed):
    folder = tmp_path / "grow/morph/round_00/records"
    folder.mkdir(parents=True)
    (folder / "trial_45_0.json.gz").write_bytes(b"unbound")
    with pytest.raises(ValueError, match="missing original binding"):
        q.run(tmp_path, "teacher", panels("round_00"))
    with pytest.raises(ValueError, match="worker count"):
        q.run(tmp_path, "eval", panels(workers=97))
    assert not observed.pools
