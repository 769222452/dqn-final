"""Two synthetic steps through the real sampler, aggregation, fitter and checkpoint code."""

import numpy as np
import pytest

from experiments.v4r.paired_admission_20261216 import batches, cohorts
from experiments.v4r.paired_admission_20261216 import fitting as f
from experiments.v4r.paired_admission_20261216.contract import CFG, CONFIG, read
from target_rl.plan_identity import content_hash


@pytest.fixture(scope="module")
def design():
    return cohorts.build(CFG, 23, 2)


def setup_fit(design, monkeypatch, variant):
    monkeypatch.setenv("TARGET_RL_CONFIG", CONFIG)
    monkeypatch.setitem(f.pc.TRAIN, "steps", 2)
    monkeypatch.setitem(f.pc.TRAIN, "eval_every", 1)
    meta = dict(
        seed=23,
        variant=variant,
        id="synthetic",
        design=design["manifest"],
        teacher=f.teacher_model()["sha256"],
    )
    return f.Aggregate(False, meta, design["holdout"])


def add_round(root, agg, design, i, parent, monkeypatch, short=1):
    cohort = design["train"][i if f.RULES["variants"][agg.meta["variant"]]["refresh"] else 0]
    args = batches.prepare(root, agg.meta, f.rname(i), f.LABEL, cohort, parent)
    binding = args[0][4]
    rows = []
    mock = {}
    for j, case in enumerate(cohort):
        key = case["case_id"]
        row = dict(
            case_id=key,
            method=f.LABEL,
            hit=False,
            G=-1.0,
            wall_s=1.0,
            t_end=0.0,
            failure_category="CERTIFICATION_REJECTED",
            n_switches=0,
        )
        obs = np.zeros((2, f.pc.OBS_DIM))
        obs[:, -6:] = f.pc.U0
        obs[:, 0] = j / 800
        obs[1, 1] = i
        plan = f.pc.U0.tolist()
        labels = [[x.tolist(), plan, plan, "FEASIBLE_HOLD", {}] for x in obs]
        if j < short:
            labels.pop()
        elif j == 1:
            labels[0][3] = "FAILED_HOLD"
            labels[1][3] = "CLIPPED_TARGET_REJECTED"
        payload = dict(row=row, labels=labels)
        digest = content_hash(payload)
        mock[key] = (payload, digest)
        rows.append(dict(row, record_sha256=digest))
    f.save(
        root / f.rname(i) / "index.json",
        dict(binding=binding, records=list(map(batches.receipt, rows))),
    )

    def get_record(path, case, method, bound, actor_hash, morph):
        assert bound == binding and actor_hash == args[0][5] and not morph
        return mock[case["case_id"]]

    monkeypatch.setattr(f, "payload", get_record)
    agg.add(root, i, rows, cohort)
    return rows


@pytest.mark.parametrize("variant", ["fresh", "unique", "guarded", "crossed", "anchored"])
def test_two_round_fit_with_strict_qualification(tmp_path, design, monkeypatch, variant):
    if variant == "crossed":
        design = cohorts.build(CFG, 23, 2, crossed=True)
    root = tmp_path / "fixed"
    agg = setup_fit(design, monkeypatch, variant)
    first = None
    for i in range(2):
        rows = add_round(root, agg, design, i, first, monkeypatch)
        assert agg.visits[i]["short_visits"] == 1
        assert agg.visits[i]["eligible_initial"] == 798
        assert agg.visits[i]["eligible_corrections"] == 798
        model, counts = agg.fit(root, i + 1)
        assert model["holdout_scenarios"] == design["holdout"]
        assert counts["total_flights"] == 799 * (i + 1) and counts["excluded_flights"] == i + 1
        assert counts["excluded_plans"] == 2 * (i + 1)
        assert model["fit_identity"]["geometry_lock"] == f.LOCK
        assert agg.fit(root, i + 1)[0] == model
        f.save(root / f.dname(i + 1) / "index.json", {})
        summary = f.metrics(root, agg, i, first, first, model, counts, rows, rows)
        assert summary["collection_skipped_short"] == 1
        reference = summary["fixed_r0_internal"]
        if i == 0:
            counts_r0 = {key: value["n"] for key, value in reference.items()}
            assert np.mean([v["mse"] for v in reference.values()]) == pytest.approx(
                summary["internal_validation_error"]
            )
        else:
            assert {key: value["n"] for key, value in reference.items()} == counts_r0
        if i == 0:
            first = model
        else:
            assert summary["collection_parent"] == first["sha256"]
            assert len(set(agg.groups)) == (700 if variant in ("fresh", "crossed") else 400)
    if variant in ("unique", "anchored"):
        w = model["first_weighting"]
        assert w["effective_train"] + w["effective_holdout"] == 798
        assert w["duplicate_visits"] == 799
    else:
        assert "first_weighting" not in model
    if variant == "anchored":
        assert model["schema"] == f.pc.ANCHORED_SCHEMA
        assert model["initial_scale"]["source"] == first["sha256"]
        broken = dict(model, initial_scale=dict(model["initial_scale"], std=[0.0] * f.pc.OBS_DIM))
        broken["sha256"] = content_hash({k: v for k, v in broken.items() if k != "sha256"})
        with pytest.raises(ValueError, match="normalization"):
            f.pc.verify_policy(broken, cfg=CFG)
        from types import SimpleNamespace

        monkeypatch.setattr(f.pc, "observe", lambda *args: agg.probe["first"][0])
        # Head selection via the same public planning method as the simulation.
        actor = f.pc.PolicyController.__new__(f.pc.PolicyController)
        actor.policy, actor.learned, actor.u = model, None, None
        actor.mean, actor.std = f.pc.feature_scale(model, initial=False)
        actor.lo, actor.hi = np.asarray(model["bounds"])
        actor.heads = [[np.asarray(v) for v in model[h]] for h in ("plan_head", "correction_head")]
        expected = f.readout(first, "plan_head", agg.probe["first"][:1])[0]
        np.testing.assert_allclose(
            actor.plan(SimpleNamespace()), actor.lo + (actor.hi - actor.lo) * expected
        )
        assert model["obs_mean"] != first["obs_mean"]
        for key in ("plan_head", "correction_head"):
            q = f.readout(model, key, agg.probe["first"])
            if key == "plan_head":
                np.testing.assert_array_equal(q, f.readout(first, key, agg.probe["first"]))
            else:
                assert model[key] != first[key]
        agg.samples[-1][1][0, 5] += 1
        with pytest.raises(ValueError, match="inconsistent first"):
            agg.fit(root, 2)
        agg.samples[-1][1][0, 5] -= 1
    path = f.model_path(root, 2)
    f.save(path, dict(model, seed=17), True)
    with pytest.raises(ValueError, match="identity mismatch"):
        agg.fit(root, 2)


def test_anchor_refits_newly_available_first_label_and_tracks_retained_parent(
    tmp_path, monkeypatch
):
    design = cohorts.build(CFG, 23, 4)
    agg = setup_fit(design, monkeypatch, "anchored")
    root = tmp_path / "fixed"
    add_round(root, agg, design, 0, None, monkeypatch)
    a, _ = agg.fit(root, 1)
    add_round(root, agg, design, 1, a, monkeypatch, short=0)
    b, _ = agg.fit(root, 2)
    assert "initial_scale" not in b
    assert a["fit_identity"]["initial_data_sha256"] != b["fit_identity"]["initial_data_sha256"]
    add_round(root, agg, design, 2, b, monkeypatch, short=0)
    c, _ = agg.fit(root, 3)
    assert c["initial_scale"]["source"] == b["sha256"]
    add_round(root, agg, design, 3, c, monkeypatch, short=0)
    d, _ = agg.fit(root, 4)
    assert d["initial_scale"] == c["initial_scale"]
    assert d["plan_head"] == b["plan_head"]


def test_lost_scenario_is_reported_before_fit(tmp_path, design, monkeypatch):
    agg = setup_fit(design, monkeypatch, "fresh")
    root = tmp_path / "fixed"
    with pytest.raises(ValueError, match="short traces"):
        add_round(root, agg, design, 0, None, monkeypatch, short=2)
    labels = read(root / f.rname(0) / "label_summary.json")
    assert labels["visits"] == 800 and labels["short_visits"] == 2
    assert labels["missing_scenarios_after_short_filter"] == [design["train"][0][0]["case_id"][:-2]]
    assert not f.model_path(root, 1).exists()
