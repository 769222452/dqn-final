"""Contracts for the evaluation-only, paired component diagnostic. No simulator launch."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.v4r.paired_admission_20261216 import head_panel as h, cohorts, batches
from experiments.v4r.paired_admission_20261216.contract import check_sampling, CONFIG, CFG
from target_rl.plan_identity import content_hash


@pytest.fixture(scope="module")
def panels():
    return h.panels(cohorts.build(CFG, 17, 2))


def test_registration_and_pairing(panels):
    crossed = cohorts.build(CFG, 17, 2, crossed=True)["manifest"]
    check_sampling(17, "crossed", crossed)
    with pytest.raises(ValueError, match="disagree"):
        check_sampling(17, "fresh", crossed)
    with pytest.raises(ValueError, match="disagree"):
        check_sampling(17, "crossed", cohorts.build(CFG, 17, 1)["manifest"])
    with pytest.raises(ValueError, match="unbound"):
        check_sampling(23, "crossed", crossed)
    assert panels == h.panels(cohorts.build(CFG, 17, 1))
    assert len(panels["minus"]) == len(panels["plus"]) == 64
    seen = set()
    for a, b in zip(panels["minus"], panels["plus"], strict=True):
        dv = b["scenario"]["dv"]
        assert 0 < dv <= CFG["disturbance"]["initial_dv_mps"]
        assert dict(a, scenario=dict(a["scenario"], dv=dv)) == b
        seen.add(a["scenario_id"])
    assert len(seen) == 32


def outcomes(panels):
    def row(c, key):
        success = key in ("B", "D")
        return dict(
            case_id=c["case_id"],
            scenario_id=c["scenario_id"],
            hit=success,
            failure_category="COMPLETED_HIT" if success else "COMPLETED_MISS",
            G=1.0 if success else -1.0,
            wall_s=1.0,
            controller=dict(
                policy_sha256=h.expected_id(key), diagnostic_case_sha256=content_hash(c)
            ),
        )

    return {s: {k: [row(c, k) for c in cases] for k in h.PAIRS} for s, cases in panels.items()}


def test_clustered_attribution(panels):
    results = outcomes(panels)
    r = h.summary(panels, results)
    assert r["flights"] == 512 and r["scenarios"] == 32 and r["conditions"] == 128
    assert r["paired"]["B-A"]["rate"]["interval95"] == [1.0, 1.0]
    assert r["paired"]["D-B-C+A"]["G"]["delta"] == 0.0
    assert r["by_sign"]["minus"]["B"]["gains_vs_A"] == 64
    signed = r["same_target_sign_contrasts"]
    assert signed["B"]["F"]["both"] == signed["A"]["M"]["neither"] == 32
    assert signed["B"]["F"]["plus_minus"]["rate"]["interval95"] == [0.0, 0.0]
    # Changing exactly one stratum in every group must produce zero bootstrap spread.
    for s in panels:
        for r in results[s]["B"][1::2]:
            r.update(hit=False, G=-1.0, failure_category="COMPLETED_MISS")
    assert h.summary(panels, results)["paired"]["B-A"]["rate"]["interval95"] == [0.5, 0.5]


@pytest.mark.parametrize(
    "kind",
    ["unpaired", "missing", "duplicated", "nan", "bad_category", "empty", "flip_sign", "flip_head"],
)
def test_no_partial_comparisons(panels, kind):
    blocks = deepcopy(panels)
    results = outcomes(panels)
    batch = results["plus"]["C"]
    if kind == "unpaired":
        blocks["minus"][0]["scenario"]["dv"] -= 1.0
    if kind == "missing":
        batch.pop()
    if kind == "duplicated":
        batch[-1] = batch[0]
    if kind == "nan":
        batch[0]["G"] = np.nan
    if kind == "bad_category":
        batch[0]["failure_category"] = "invalid"
    if kind == "empty":
        del results["minus"]["D"]
    if kind == "flip_sign":
        results["minus"]["C"] = batch
    if kind == "flip_head":
        results["plus"]["A"] = batch
    with pytest.raises(ValueError):
        h.summary(blocks, results)


def test_diagnostic_cannot_enter_fit(tmp_path, panels):
    cases = panels["plus"]
    meta = dict(
        design={"rounds": 2, "train": [{}, dict(cases_sha256=content_hash(cases))]},
        id="sandbox",
        seed=17,
        variant="fresh",
    )
    with pytest.raises(ValueError, match="diagnostic model"):
        batches.prepare(tmp_path / "morph", meta, "round_01", "relabel", cases, {"head_pair": []})


def test_frozen_sources_are_routed_separately(monkeypatch):
    # Different normalization for the two heads is intentional.
    monkeypatch.setenv("TARGET_RL_CONFIG", CONFIG)
    env = SimpleNamespace(morph=True)
    monkeypatch.setattr(h.pc, "verify_policy", lambda x, **kw: x)
    monkeypatch.setattr(h.pc, "observe", lambda e, d, u: np.ones(h.pc.OBS_DIM))

    def source(i):
        return dict(
            seed=17,
            fit_identity={"fit_seed": 17},
            sha256=str(i),
            obs_mean=[i] * h.pc.OBS_DIM,
            obs_std=[1.0] * h.pc.OBS_DIM,
            plan_head=[np.ones((h.pc.OBS_DIM, 6)) * 0.02, np.zeros(6)],
            correction_head=[np.ones((h.pc.OBS_DIM, 6)) * 0.015, np.zeros(6)],
            certifier_q_margin=h.Q,
            drag_model=h.teacher_model(),
            phases=h.pc.SPEC["phases"],
            delta=h.pc.DELTA,
            bounds=h.pc.bounds(CFG),
        )

    sources = {8: source(0), 9: source(2)}
    for a, b in h.PAIRS.values():
        first = h.Student(env, sources[a])
        later = h.Student(env, sources[b])
        model = h.DiagnosticStudent(env, dict(head_pair=[sources[a], sources[b]]))
        np.testing.assert_array_equal(model.plan(env), first.plan(env))
        model.u = later.u = h.pc.U0.copy()
        np.testing.assert_array_equal(model.plan(env), later.plan(env))
