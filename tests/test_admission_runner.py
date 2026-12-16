"""Exercise collection lineage and restarts with no flight or production model fitting."""

import numpy as np
import pytest

from experiments.v4r.paired_admission_20261216 import batches, cohorts, panel
from experiments.v4r.paired_admission_20261216 import runner as r
from experiments.v4r.paired_admission_20261216.contract import (
    CFG,
    CONFIG,
    LABEL,
    NET,
    read,
    teacher_model,
)
from target_rl.plan_identity import content_hash
from target_rl.v4r import policy_control as pc


def samples():
    data, keys, groups, states = [], [], [], []
    for i in range(2):
        for j in range(8):
            key = f"ld_{j // 2}_{'MF'[j % 2]}"
            obs = np.zeros((2, pc.OBS_DIM))
            obs[:, -6:] = pc.U0
            obs[0, 0] = j + 10
            obs[1, 0] = i
            data.append((f"r{i}_{key}", obs, np.tile(pc.U0, (2, 1))))
            states.append(["FEASIBLE_HOLD", "ACCEPTED_IMPROVEMENT"])
            keys.append(key)
            groups.append(key[:-2])
    return dict(
        samples=data,
        drag_model=teacher_model(),
        scenario_groups=groups,
        label_statuses=states,
        training_targets=[t.copy() for _, _, t in data],
        cfg=dict(pc.TRAIN, steps=2, batch=4, eval_every=1),
        seed=17,
    ), keys


def test_explicit_holdout_and_optional_exact_weighting(monkeypatch):
    monkeypatch.setenv("TARGET_RL_CONFIG", CONFIG)
    args, keys = samples()
    orig = pc.fit_policy(**args)
    held = orig["holdout_scenarios"]
    assert pc.fit_policy(**args, holdout_groups=held) == orig
    unique = pc.fit_policy(**args, holdout_groups=held, initial_case_keys=keys)
    assert pc.verify_policy(unique, cfg=CFG)["first_weighting"] == dict(
        rule="once_per_case", effective_train=6, effective_holdout=2, duplicate_visits=8
    )
    assert unique["fit_counts"] == orig["fit_counts"]
    assert unique["label_training"]["train_correction_labels"] == 12
    assert unique["obs_mean"][0] != orig["obs_mean"][0]
    # Changing the validation group does not leak into input normalization.
    for i, k in enumerate(args["scenario_groups"]):
        if k in held:
            args["samples"][i][1][:, 0] += 10000
    changed = pc.fit_policy(**args, holdout_groups=held, initial_case_keys=keys)
    assert changed["obs_mean"] == unique["obs_mean"] and changed["obs_std"] == unique["obs_std"]


def test_nonidentical_first_label_is_not_silently_dropped():
    args, keys = samples()
    args["samples"][-1][1][0, 0] += 1
    with pytest.raises(ValueError, match="inconsistent first"):
        pc.fit_policy(**args, initial_case_keys=keys)
    for bad in ([], ["unknown"], ["ld_2", "ld_2"], sorted(set(args["scenario_groups"]))):
        with pytest.raises(ValueError, match="holdout"):
            pc.fit_policy(**args, holdout_groups=bad)


def trial(seed):
    return [
        dict(case_id=f"ld_{seed + i}_{s}", scenario_id=f"L2_{seed + i}") for i in range(4) for s in "FM"
    ]


def mock_runner(monkeypatch, *, stop_early=False):
    calls = []
    design = dict(
        holdout=[],
        train=[trial(10), trial(20), trial(30)],
        dev=trial(100),
        gate=[trial(200), trial(300)],
    )

    class Aggregate:
        def __init__(self, morph, meta, held):
            self.morph = morph

        def add(self, *args):
            pass

        def fit(self, root, n):
            model = {"sha256": f"{root.name}-{n}"}
            batches.save(r.model_path(root, n), model)
            return model, {}

    def batch(root, meta, name, method, cohort, models):
        data = {}
        for arm, m in models.items():
            actor = m["sha256"] if m else None
            calls.append((name, arm, actor, cohort[0]["scenario_id"]))
            batches.save(root / arm / name / "binding.json", dict(actor=actor))
            batches.save(
                root / arm / name / "index.json",
                dict(stage=name, actor=actor, timing=dict(worker_seconds=8.0)),
            )
            # Candidate 2 wins on development but loses on the independent comparison.
            hit = name in ("development_v02", "parent_v02", "candidate_v03")
            data[arm] = [
                dict(
                    c,
                    hit=hit,
                    G=1.0 if hit else 0.0,
                    dD_km=0.0,
                    dV_mps=0.0,
                    failure_category="COMPLETED_HIT" if hit else "COMPLETED_MISS",
                )
                for c in cohort
            ]
        return data

    def metrics(d, agg, i, parent, previous, current, counts, visits, dev):
        if i == 2:
            assert previous["sha256"] == f"{d.name}-2"
        return dict(
            generation=i + 1,
            experiment="test",
            collection_parent=parent["sha256"] if parent else None,
            model_sha256=current["sha256"],
            file_sha256=r.file_sha256(r.model_path(d, i + 1)),
            collection_sha256=r.file_sha256(d / r.rname(i) / "index.json"),
            development_sha256=r.file_sha256(d / r.dname(i + 1) / "index.json"),
            development_hits=sum(y["hit"] for y in dev),
            development_mean_G=sum(y["G"] for y in dev) / len(dev),
            morph=agg.morph,
        )

    def stop(hist):
        done = len(hist) == 3 or (stop_early and len(hist) == 2 and not hist[0]["morph"])
        return {"status": "MAX_GENERATIONS_REACHED" if done else "INSUFFICIENT_EVIDENCE"}

    monkeypatch.setattr(r, "Aggregate", Aggregate)
    monkeypatch.setattr(r, "progress", lambda *a, **kw: None)
    monkeypatch.setattr(r, "metrics", metrics)
    monkeypatch.setattr(r, "run_batch", batch)
    monkeypatch.setattr(r, "decision", stop)
    monkeypatch.setattr(r, "model_pointer", lambda d, h, n: dict(generation=n))
    return design, calls


def test_final_summary_distinguishes_development_best_and_accepted(tmp_path, monkeypatch):
    from experiments.v4r.paired_admission_20261216 import report

    design, _ = mock_runner(monkeypatch, stop_early=True)
    meta = dict(id="test", variant="guarded", seed=17)
    selected = r.run(tmp_path, meta, design)
    monkeypatch.setattr(report, "decision", r.decision)
    monkeypatch.setattr(report.pc, "verify_policy", lambda m, cfg: m)

    def rows(root, name, method, cases, meta, model):
        return r.run_batch(root.parent, meta, name, method, cases, {root.name: model})[root.name]

    monkeypatch.setattr(report, "read_rows", rows)
    assert report.finalize(tmp_path, meta, design, selected) == (6 + 10) * 8
    saved = read(tmp_path / "paired_development.json")
    assert saved["arms"]["fixed"]["selection"]["current"]["generation"] == 1
    assert saved["arms"]["morph"]["selection"]["current"]["generation"] == 3
    assert saved["arms"]["fixed"]["development"]["hits"] == 0
    assert saved["arms"]["morph"]["selection"]["best_development"]["generation"] == 2
    assert "accepted" not in saved["morph_minus_fixed"] and not saved["test_used"]
    assert (tmp_path / "fixed/generation_history.csv").is_file()
    assert (tmp_path / "report_ZH.md").is_file()
    batches.save(tmp_path / "fixed" / "parent_v02" / "index.json", {}, True)
    with pytest.raises(ValueError, match="altered"):
        report.finalize(tmp_path, meta, design, selected)


def test_diagnostic_controls_leave_second_half_blind():
    order = list("abcd")
    h, m = "COMPLETED_HIT", "COMPLETED_MISS"
    cases = {"1": [m, m, h, h], "2": [m, h, m, m], "3": [h, h, m, h], "4": [m, m, m, m]}
    events = {k: dict(zip(order, v)) for k, v in cases.items()}
    a = panel.controls(events, order)
    assert a["per_group"] == 1 and a["groups"]["always"]["hits"] == 1
    assert a["groups"]["mixed"]["hits"] == 0
    for e in events.values():
        e["c"] = e["d"] = h
    b = panel.controls(events, order)
    for k, g in b["groups"].items():
        assert g["targets"] == a["groups"][k]["targets"] and g["hits"] == 2
    del events["2"]
    assert panel.controls(events, order)["status"] == "INSUFFICIENT_EVIDENCE"


@pytest.mark.parametrize(
    "variant,collector,new_data",
    [("guarded", 1, False), ("unique", 1, False), ("latest", 2, False), ("fresh", 1, True),
     ("crossed", 1, True), ("anchored", 1, False)],
)
def test_next_collection_uses_admitted_model_not_development_winner(
    tmp_path, monkeypatch, variant, collector, new_data
):
    design, calls = mock_runner(monkeypatch)
    meta = {"variant": variant, "id": "test"}
    result = r.run(tmp_path, meta, design)
    for arm in r.ARMS:
        assert ("round_02", arm, f"{arm}-{collector}", "L2_30" if new_data else "L2_10") in calls
        assert ("parent_v03", arm, f"{arm}-{collector}", "L2_300") in calls
        assert ("candidate_v03", arm, f"{arm}-3", "L2_300") in calls
        regressed = read(tmp_path / arm / "admission_02.json")
        assert not regressed["score"]["accepted"] and regressed["score"]["losses"] == 8
        assert regressed["next_generation"] == collector
        assert result[arm]["current"]["generation"] == 3
        assert result[arm]["best_development"]["generation"] == 2
        assert not result[arm]["test_used"]
    assert len(calls) == 20
    assert r.run(tmp_path, meta, design) == result
    (tmp_path / "fixed" / "candidate_v02" / "index.json").unlink()
    with pytest.raises(ValueError, match="missing evidence"):
        r.run(tmp_path, meta, design)


def test_interruption_and_asymmetric_stopping(tmp_path, monkeypatch):
    design, calls = mock_runner(monkeypatch, stop_early=True)
    batch = r.run_batch

    def interrupted(root, meta, name, *a):
        if name == "candidate_v02":
            raise RuntimeError("interrupted")
        return batch(root, meta, name, *a)

    monkeypatch.setattr(r, "run_batch", interrupted)
    meta = {"id": "test", "variant": "guarded"}
    with pytest.raises(RuntimeError, match="interrupted"):
        r.run(tmp_path, meta, design)
    assert not (tmp_path / "morph" / "admission_02.json").exists()
    monkeypatch.setattr(r, "run_batch", batch)
    result = r.run(tmp_path, meta, design)
    assert result["fixed"]["current"]["generation"] == 1
    assert result["morph"]["current"]["generation"] == 3
    assert all(v[1] != "fixed" for v in calls if v[0] == "round_02")
    (tmp_path / "STOP").touch()
    with pytest.raises(RuntimeError, match="manual stop"):
        r.run(tmp_path, meta, design)


def test_real_split_role_and_crossed_panel(tmp_path):
    d = cohorts.build(CFG, 17, 2)
    meta = {"design": d["manifest"], "variant": "guarded", "seed": 17, "id": "dry"}
    assert batches.expected_digest(meta, "round_01", LABEL) == content_hash(d["train"][0])
    assert batches.expected_digest(meta, "candidate_v02", NET) == content_hash(d["gate"][0])
    with pytest.raises(ValueError):
        batches.expected_digest(meta, "parent_v01", NET)
    with pytest.raises(ValueError):
        batches.expected_digest(meta, "round_01", NET)
    tasks = batches.prepare(tmp_path / "fixed", meta, "round_00", LABEL, d["train"][0], None)
    assert len(tasks) == 800
    with pytest.raises(ValueError, match="unregistered"):
        batches.prepare(tmp_path / "fixed", meta, "round_00", LABEL, d["dev"], None)
    cross, blocks = panel.prepare_panel(d)
    assert len(blocks) == 12 and cross["n_pairs"] == 144 and cross["batch_size"] == 24
    assert sorted(c["case_id"] for c in blocks["diagnostic_00"]) == sorted(
        c["case_id"] for c in blocks["diagnostic_11"]
    )
    results = {
        k: {arm: [dict(c, failure_category="COMPLETED_HIT") for c in block] for arm in r.ARMS}
        for k, block in blocks.items()
    }
    output = panel.summarize(blocks, results)
    assert output["diagnostic_only"] and output["arms"]["fixed"]["hits"] == 288
    assert (
        len(output["arms"]["morph"]["target"]) == 24
        and len(output["arms"]["morph"]["disturbance"]) == 12
    )
    del results["diagnostic_02"]
    with pytest.raises(ValueError):
        panel.summarize(blocks, results)
