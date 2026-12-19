"""Run outside the pinned source checkout. All training loops here use synthetic rows."""

import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import launch  # noqa: F401
from app import contract as c, correction, dual, fitting, repair, weighting
from target_rl.v4r import policy_control as pc


@pytest.fixture(scope="module")
def original():
    return repair.h.reference_models(BASE / "evidence")["11"]["head_pair"][0]


def view_for(split):
    x = np.zeros((5, pc.OBS_DIM))
    x[:, -6:] = pc.U0
    r = np.tile(pc.U0, (5, 1))
    r[[1, 3], 0] += 0.02
    # A raw trial and an 'accepted' status alone do not say that the plan changed.
    q = np.asarray(
        [
            "FEASIBLE_HOLD",
            "ACCEPTED_IMPROVEMENT",
            "ACCEPTED_IMPROVEMENT",
            "FAILED_HOLD",
            "CLIPPED_TARGET_REJECTED",
        ]
    )
    return (split, x, r), q, r.copy()


def test_eligibility_uses_executable_delta():
    samples, sts, targets = map(list, zip(view_for("a"), view_for("b")))
    view = SimpleNamespace(samples=samples, statuses=sts, targets=targets, groups=["fit", "held"])
    for block in correction.examples(view, {"held"}, False).values():
        assert block[2].tolist() == [True, False]
    targets[0][1, 0] += 0.4
    with pytest.raises(ValueError, match="executable"):
        correction.examples(view, {"held"}, False)


def test_hold_only_never_claims_improvement():
    block = dict(all=dict(n=5, mse=0.1), changed=dict(n=0, mse=None), hold=dict(n=5, mse=0.1))
    assert not correction.accepts_screen(dict(holdout=block), dict(holdout=block))


def test_no_approval_from_held_holds_alone():
    a = {
        "holdout": {
            "all": dict(n=5, mse=0.4),
            "changed": dict(n=2, mse=0.6),
            "hold": dict(n=3, mse=0.3),
        }
    }
    b = deepcopy(a)
    b["holdout"]["all"]["mse"] = 0.35
    b["holdout"]["changed"]["mse"] = 0.65
    assert not correction.accepts_screen(a, b)
    b["holdout"]["changed"]["mse"] = 0.55
    assert correction.accepts_screen(a, b)
    b["holdout"]["hold"]["n"] = 4
    with pytest.raises(ValueError, match="unpaired"):
        correction.accepts_screen(a, b)


@pytest.mark.parametrize("change", ["order", "scale", "seed", "frozen", "bounds"])
def test_model_tampering_rejected(tmp_path, change):
    path = tmp_path / "repair.json"
    m = repair.package(BASE / "evidence", path)
    assert repair.load(path) == m
    if change == "order":
        m["head_pair"].reverse()
    if change == "scale":
        m["head_pair"][1]["obs_std"][0] *= 2
    if change == "seed":
        m["head_pair"][0]["seed"] = 23
    if change == "bounds":
        m["head_pair"][1]["bounds"][0][0] += 0.05
    if change == "frozen":
        with pytest.raises(ValueError):
            repair.controller(SimpleNamespace(morph=False), path)
        return
    with pytest.raises(ValueError):
        repair.verify(m)


def test_controller_shared_state_history(monkeypatch, tmp_path):
    path = tmp_path / "repair.json"
    pair = repair.package(BASE / "evidence", path)
    env = SimpleNamespace(morph=True)
    seen = []

    def obs(env, learned, prev):
        seen.append(prev.copy())
        return np.r_[np.zeros(pc.OBS_DIM - 6), prev]

    monkeypatch.setattr(pc, "observe", obs)
    ctrl = repair.controller(env, path)
    initial, rest = (repair.h.Student(env, m) for m in pair["head_pair"])
    first = ctrl.plan(env)
    assert np.array_equal(first, initial.plan(env))
    ctrl.u = first.copy()
    rest.u = first.copy()
    assert np.array_equal(ctrl.plan(env), rest.plan(env))
    assert np.array_equal(seen[-2], first)


@pytest.mark.parametrize("morph", [False, True])
@pytest.mark.parametrize("variant", ["anchored", "fresh"])
@pytest.mark.parametrize("mode", ["uniform", "dual"])
def test_two_generation_fit_resume_and_anchor(tmp_path, monkeypatch, morph, variant, mode):
    monkeypatch.setitem(pc.TRAIN, "steps", 3)
    monkeypatch.setitem(pc.TRAIN, "eval_every", 1)
    held = [f"held_{j:03d}" for j in range(100)]
    meta = dict(
        variant=variant,
        seed=17,
        id="synthetic",
        correction_mode=mode,
        design=dict(holdout_sha256=c.content_hash(held)),
    )
    agg = fitting.Aggregate(morph, meta, held)
    parent = None
    for rnd in (0, 1):
        groups = [f"fit_{rnd if variant == 'fresh' else 0}_{j:03d}" for j in range(4)] + (
            held if not rnd or variant == "anchored" else []
        )
        for i, group in enumerate(groups):
            key = group + "_0"
            sample, status, target = view_for(f"r{rnd}_{key}")
            sample[1][:, 0] = i * 0.01
            sample[1][1:, 1] = rnd
            agg.samples.append(sample)
            agg.st.append(status)
            agg.targets.append(target)
            agg.visit_keys.append(key)
            agg.groups.append(group)
        agg.indices.append({})
        agg.history.append(dict(actor=parent["sha256"] if parent else None))
        model, counts = agg.fit(tmp_path, rnd + 1)
        assert dual.verify(model) == model
        assert model["fit_identity"].get("geometry_lock") == (None if morph else c.LOCK)
        assert counts["total_flights"] == len(agg.samples)
        assert agg.fit(tmp_path, rnd + 1)[0] == model
        if variant == "anchored" and rnd:
            assert np.array_equal(dual.primary(parent)["plan_head"][0], model["plan_head"][0])
            assert model["initial_scale"]["source"] == dual.primary(parent)["sha256"]
        report = fitting.reference_loss(agg, model)
        assert report["correction_by_change"]["changed"]["n"] == 100
        assert report["correction_by_change"]["hold"]["n"] == 100
        assert np.isfinite(fitting.mse(model, "holdout_rmse"))
        assert weighting.behavior_id(model)
        parent = model


def test_immutable_dual_validation(original):
    assert dual.verify(original) is original
    invalid = dict(original, dual={})
    with pytest.raises(ValueError):
        dual.verify(invalid)


def test_dual_candidate_matches_average(monkeypatch):
    # No external data required. This is the same sigmoid average from training.
    arrays = [np.zeros((pc.OBS_DIM, 6)), np.linspace(-2, 2, 6)]
    other = [arrays[0], -arrays[1]]
    actor = object.__new__(dual.DualStudent)
    actor.u = np.array([0.7, 0.75, 0.8, 0.4, 0.45, 0.5])
    actor.mean = np.zeros(pc.OBS_DIM)
    actor.std = np.ones(pc.OBS_DIM)
    actor.delta = pc.DELTA
    actor.morph = True
    actor.lo = np.zeros(6)
    actor.hi = np.ones(6)
    actor.learned = None
    actor.heads = [None, arrays]
    actor.extra = other
    monkeypatch.setattr(pc, "observe", lambda *args: np.ones(pc.OBS_DIM))
    keep = actor.u.copy()
    assert np.allclose(actor.plan(SimpleNamespace(morph=True)), keep, rtol=0, atol=1e-15)
    assert np.array_equal(actor.u, keep)
