"""Scenario isolation and complete, tamper-evident plan selector artifacts."""
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))


@pytest.fixture(autouse=True)
def v4e_config(monkeypatch):
    from target_rl import config
    monkeypatch.setenv("TARGET_RL_CONFIG", str(ROOT/"configs"/"v4e.yaml"))
    monkeypatch.setenv("TARGET_RL_LIBRARY", "F8D2000B")
    config.load.cache_clear()
    yield
    config.load.cache_clear()


def raw_labels(ncases=8):
    from target_rl.plan_learning import BASE, PLANS, PLAN_TIMES
    from target_rl.policy import NAMES
    rows = []
    for case in range(ncases):
        for t in PLAN_TIMES:
            f = np.zeros(len(NAMES))
            f[0], f[1], f[3] = case/10., 2.-case/100., t/1200.
            for p in range(len(PLANS)):
                dd = 20. if p == BASE else 10.+p/5.-case
                dv = 5.
                rows.append(dict(case=case, t=t, plan=p, features=f.tolist(), G_end=-.1*abs(dd),
                                 dD=dd, dV=dv, failed=False, reason="horizon", hit=False))
    return rows


def data(ncases=8):
    from target_rl.plan_learning import build_dataset
    return build_dataset(raw_labels(ncases))


def test_partial_state_is_not_silently_treated_as_complete():
    from target_rl.plan_learning import build_dataset
    rows = raw_labels(2)
    with pytest.raises(ValueError, match="Incomplete plan states"):
        build_dataset(rows[:-1])
    with pytest.raises(ValueError, match="Incomplete plan states"):
        build_dataset(rows, expected_states=[(c, t) for c in range(3) for t in (0., 300., 600., 900.)])


def test_failed_branches_are_kept_unreachable_prefix_is_explicit():
    from target_rl.plan_learning import build_dataset
    rows = raw_labels(2)
    rows[0].update(failed=True, G_end=-4., reason="PHYSICAL_LIMIT")
    for r in rows:
        if r["case"] == 1 and r["t"] == 900.:
            r.update(record_status="unreachable", features=None, reason="prefix_certification_rejected")
    d = build_dataset(rows)
    assert len(d["keys"]) == 7
    assert d["coverage"]["scientific_failed_labels"] == 1
    assert d["G"][0, 0] == -4.
    assert d["coverage"]["unreachable_states"] == [dict(case=1, t=900., plans=16,
                                                              reasons=["prefix_certification_rejected"])]


def test_unresolved_record_status_and_nonfinite_outcome_cannot_enter_fit():
    from target_rl.plan_learning import build_dataset
    for status in ("numerical_failure", "execution_failure", "unknown"):
        rows = raw_labels(2)
        rows[0]["record_status"] = status
        with pytest.raises(ValueError, match="Unresolved non-completed plan labels"):
            build_dataset(rows)
    rows = raw_labels(2)
    rows[0]["G_end"] = float("nan")
    with pytest.raises(ValueError, match="Unresolved numerical/missing label"):
        build_dataset(rows)


def test_no_reachable_late_states_is_explicit_and_time_metrics_are_empty():
    from target_rl.plan_learning import build_dataset, headroom, decision_metrics, _fit_schedule, BASE
    rows = raw_labels(4)
    for r in rows:
        if r["t"] > 0.:
            r.update(record_status="unreachable", features=None)
    d = build_dataset(rows)
    assert len(d["keys"]) == 4
    assert len(d["coverage"]["unreachable_states"]) == 12
    assert headroom(d)["by_time"]["900"] == dict(states=0)
    assert decision_metrics(d, [], []) == dict(states=0)
    schedule = _fit_schedule(d, np.arange(4), "G")
    assert schedule["gain"]["900"] == 0.
    schedule["margin"] = 0.
    from target_rl.plan_learning import select
    assert select(schedule, d["X"][0], 900.) == BASE


def test_conflicting_label_duplicate_and_different_fork_features_rejected():
    from target_rl.plan_learning import build_dataset
    rows = raw_labels(2)
    duplicate = dict(rows[0], G_end=123.)
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        build_dataset(rows+[duplicate])
    rows[1]["features"] = list(rows[1]["features"])
    rows[1]["features"][0] += .01
    with pytest.raises(ValueError, match="identical features"):
        build_dataset(rows)


def test_folds_bootstrap_and_member_normalizers_use_disjoint_scenarios():
    from target_rl.plan_learning import grouped_folds, make_member_jobs, inputs
    d = data(12)
    train = np.flatnonzero(d["groups"] < 8)
    test = np.flatnonzero(d["groups"] >= 8)
    fold = grouped_folds(d["groups"], 4, np.random.default_rng(5))
    for group in set(d["groups"]):
        assert len(set(fold[d["groups"] == group])) == 1
    jobs, meta = make_member_jobs(d, train, "G", np.random.default_rng(17), steps=2)
    for job, norm, split in zip(jobs, meta["member_normalizers"], meta["fit_splits"]):
        assert not set(split["training_scenarios"]) & set(split["early_stop_scenarios"])
        assert not set(split["training_scenarios"] + split["early_stop_scenarios"]) & set(d["groups"][test])
        boot = np.asarray(split["training_rows"])
        np.testing.assert_allclose(norm["mu"], d["X"][boot][:, inputs()].mean(0), rtol=0., atol=2e-15)
        assert len(job["Xo"]) > 0
    changed = copy.deepcopy(d)
    changed["X"][test] = 1.e9
    changed["G"][test] = -1.e8
    changed_jobs, changed_meta = make_member_jobs(changed, train, "G", np.random.default_rng(17), steps=2)
    assert meta == changed_meta
    for a, b in zip(jobs, changed_jobs):
        for key in ("X", "A", "Xo", "Ao"):
            np.testing.assert_array_equal(a[key], b[key])


def test_saved_neural_selector_has_exact_prediction_and_detects_tampering(tmp_path):
    from target_rl.plan_learning import fit_all, save_selector, load_selector, scores, select
    d = data(6)
    sel = fit_all(d, np.arange(len(d["keys"])), np.random.default_rng(3), steps=3)[("mlp", "G")]
    sel["margin"] = .02
    identity = dict(source="abc", resolved_config="xyz")
    path = tmp_path/"selector.json"
    artifact = save_selector(path, sel, identity, d["label_digest"], seed=3)
    loaded = load_selector(path, identity, d["label_digest"])
    assert len(loaded["parameters"]["members"]) == 5
    np.testing.assert_array_equal(scores(loaded, d, np.arange(len(d["keys"]))),
                                  scores(sel, d, np.arange(len(d["keys"]))))
    assert select(loaded, d["X"][0], 0.) == select(sel, d["X"][0], 0.)
    assert artifact["selector_sha256"] == loaded["selector_sha256"]
    with pytest.raises(ValueError, match="experiment identity"):
        load_selector(path, dict(source="different"))
    raw = json.loads(path.read_text())
    raw["parameters"]["members"][0][0][0][0][0] += 1.
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="content hash"):
        load_selector(path)


def test_fixed_is_one_whole_flight_plan_and_never_threshold_stays_base(tmp_path):
    from target_rl.plan_learning import BASE, _fit_fixed, select, save_selector, load_selector
    d = data(4)
    initial = d["t"] == 0.
    d["G"][initial, 1] = 2.
    d["G"][~initial, 3] = 100.
    sel = _fit_fixed(d, np.arange(len(d["keys"])), "G")
    sel["margin"] = 0.
    assert sel["plan"] == 1
    assert all(select(sel, d["X"][0], t) == 1 for t in (0., 300., 600., 900.))
    sel["margin"] = math.inf
    save_selector(tmp_path/"fixed.json", sel, "identity", d["label_digest"])
    loaded = load_selector(tmp_path/"fixed.json", "identity")
    assert loaded["parameters"]["margin"] == "never"
    assert select(loaded, d["X"][0], 0.) == BASE


def test_nested_cv_never_reads_outer_outcomes_or_features():
    from target_rl.plan_learning import nested_fit, policy_fingerprint
    d = data(8)
    train = np.flatnonzero(d["groups"] < 6)
    test = np.flatnonzero(d["groups"] >= 6)
    first = nested_fit(d, train, np.random.default_rng(19), inner=3, steps=2)
    altered = copy.deepcopy(d)
    altered["X"][test] = -1.e7
    altered["G"][test] = 1.e6
    altered["S"][test] = -1.e5
    second = nested_fit(altered, train, np.random.default_rng(19), inner=3, steps=2)
    for key in first:
        assert policy_fingerprint(first[key]) == policy_fingerprint(second[key])
        for split in first[key]["inner_folds"]:
            assert not set(split["training_scenarios"]) & set(split["validation_scenarios"])
            assert set(split["training_scenarios"]+split["validation_scenarios"]) <= set(range(6))


def test_complete_learning_run_resumes_and_keeps_both_targets_and_all_files(tmp_path):
    from target_rl.plan_learning import run_learning, load_selector
    d = data(8)
    result = run_learning(d, tmp_path, dict(source="synthetic-test"), seeds=(0,), steps=1)
    assert len(result["selectors"]) == 9
    assert {r["target"] for n, r in result["selectors"].items() if n != "start_rule"} == {"G", "S"}
    before = {p.name: p.read_bytes() for p in (tmp_path/"selectors").glob("*.json") if p.name != "index.json"}
    for p in (tmp_path/"selectors").glob("*.json"):
        if p.name != "index.json":
            load_selector(p, dict(source="synthetic-test"), d["label_digest"])
    again = run_learning(d, tmp_path, dict(source="synthetic-test"), seeds=(0,), steps=1)
    assert result["selectors"] == again["selectors"]
    after = {p.name: p.read_bytes() for p in (tmp_path/"selectors").glob("*.json") if p.name != "index.json"}
    assert before == after
    with pytest.raises(ValueError, match="identity mismatch"):
        run_learning(d, tmp_path, dict(source="changed"), seeds=(0,), steps=1)
    outer_path = tmp_path/"outer_cv"/"seed0"/"fold0"/"predictions.json"
    raw = json.loads(outer_path.read_text())
    raw["predictions"].pop()
    outer_path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="content hash mismatch"):
        run_learning(d, tmp_path, dict(source="synthetic-test"), seeds=(0,), steps=1)


def test_network_fit_spawned_worker_matches_serial_fit():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from threadpoolctl import threadpool_limits
    from target_rl.plan_learning import make_member_jobs, _fit_member_task, _worker_init
    d = data(4)
    jobs, _ = make_member_jobs(d, np.arange(len(d["keys"])), "G", np.random.default_rng(5), steps=2)
    with threadpool_limits(limits=1):
        serial = [_fit_member_task(j) for j in jobs[:2]]
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn"), initializer=_worker_init) as executor:
            parallel = list(executor.map(_fit_member_task, jobs[:2]))
    assert serial == parallel
