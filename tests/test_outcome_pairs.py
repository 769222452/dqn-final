"""No simulator. Build signed synthetic records, including interrupted checkpoints."""
from __future__ import annotations

import gzip
import json

import pytest

from experiments.v4r.paired_outcome_study.outcomes import audit_outcomes, main
from target_rl.plan_identity import content_hash, snapshot_hash, file_sha256
from target_rl.v4r.validation import InvalidScientificOutcome


POLICY = "a"*64
CFG = dict(mission=dict(duration_s=1200), hit=dict(range_km=5, speed_mps=25),
           reward=dict(hit_bonus=1., violation=-4., shape="log_tol", miss_cap=3.))
CASE = dict(case_id="ld_80010_F", scenario_id="L2_80010", scenario=dict(level="L2", seed=80010),
            target=dict(name="synthetic", range_km=10., speed_mps=20.))
TIME = 1152


def _sign(data):
    data["id"] = content_hash({k: v for k, v in data.items() if k != "id"})
    return data


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sign(data), allow_nan=False), encoding="utf-8")
    return data


def _end(kind):
    hit, refused = kind == "hit", kind == "refused"
    return dict(seed=80010, level="L2", target="synthetic", target_range_km=10., target_speed_mps=20.,
                G=1. if hit else -4. if refused else -.5, hit=hit, t_end=TIME if refused else 1200,
                range_km=10. if hit else 20., V_end=20., dD_km=0. if hit else 10., dV_mps=0.,
                reason="NOT_CERTIFIED" if refused else "END", wall_s=0.4, min_margin=0.1,
                failure_category={"hit": "COMPLETED_HIT", "miss": "COMPLETED_MISS",
                                  "refused": "CERTIFICATION_REJECTED"}[kind])


def _snapshot(t):
    return dict(schema="plan-flight-state/1", attributes=dict(x=[1], t=t, done=False),
                scenario=CASE["scenario"], target=CASE["target"])


def _trace(path, experiment_id, branch, result, action):
    parent = branch == "parent"
    start = 0 if parent else TIME
    meta = dict(experiment_id=experiment_id, branch=branch)
    if parent:
        meta.update(case_id=CASE["case_id"], policy_sha256=POLICY)
    else:
        meta.update(snapshot_hash=snapshot_hash(_snapshot(TIME)), parent_policy_sha256=POLICY)
    rows = [dict(kind="header", schema="plan-flight-evidence/1", metadata=meta,
                 initial_state=_snapshot(start))]
    refused = result["reason"] == "NOT_CERTIFIED"
    for t in range(start, result["t_end"] + int(refused), 3):
        reject = t == result["t_end"]
        end = t if reject else t+3
        execution = None if reject else dict(chosen_action=action, pool_key="A",
                                             truth_rollout=dict(x=[[1]]), reward=0., done=end == 1200)
        rows.append(dict(kind="decision", before=dict(t=t, x=[1], chain_state={}),
                         status_reason=result["reason"] if end == 1200 or reject else None,
                         x_end=[1], t_end=end, execution=execution))
    result["evidence_stats"] = dict(attempted_steps=len(rows)-1, committed_steps=len(rows)-1-int(refused))
    rows.append(dict(kind="outcome", **result))
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)
    return file_sha256(path)


def _archive(root, *, parent_kind="miss", wrong_reward=False, wrong_state_cfg=False,
             test_open=False, repeated=False):
    folder = root / "cases" / CASE["case_id"]
    folder.mkdir(parents=True)
    unrun = dict(CASE, case_id="ld_80010_M")
    manifest = _save(root/"manifest.json", dict(schema="v4r-recovery-pilot/1",
                     resolved_config=CFG, config_sha256=content_hash(CFG),
                     parent_policy=dict(content_sha256=POLICY), times=[TIME],
                     final_test_opened=test_open, max_candidates_per_state=4,
                     selected=[dict(case=CASE), dict(case=CASE if repeated else unrun)]))
    eid = manifest["id"]
    state = _sign(dict(schema="v4r-recovery-branch/1", experiment_id=eid,
                       policy_sha256=POLICY, config_sha256="0"*64 if wrong_state_cfg else content_hash(CFG),
                       flight=_snapshot(TIME), snapshot_hash=snapshot_hash(_snapshot(TIME)),
                       controller=dict(u=[.3]*6, next_cycle=TIME, cycles=24)))
    parent = _end(parent_kind)
    _save(folder/"parent.json", dict(case_id=CASE["case_id"], experiment_id=eid, parent=parent,
          evidence_sha256=_trace(folder/"parent_steps.jsonl.gz", eid, "parent", parent, 0),
          reached_times=[TIME], requested_times=[TIME], snapshots={str(TIME): state}))
    keys = dict(experiment_id=eid, state_id=state["id"], snapshot_hash=state["snapshot_hash"])
    proposals = [[.1*i]*6 for i in range(1, 5)]
    tested = [dict(name=f"p{i}", plan=p, feasible=True, complete=True, terminal_score=i)
              for i, p in enumerate(proposals)]
    _save(folder/f"screen_{TIME}.json", dict(keys, schema="v4r-nominal-recovery-screen/1",
          parent_policy_sha256=POLICY, certified=False, candidate_plan=proposals[0],
          candidate_plans=proposals, screening=dict(tested=tested)))
    base = _end(parent_kind)
    _save(folder/f"baseline_{TIME}.json", dict(keys, policy_sha256=POLICY, candidate=None, result=base,
          plans=[dict(t=TIME, source="frozen_parent", parameters=[.6]*6)],
          evidence_sha256=_trace(folder/f"baseline_{TIME}_steps.jsonl.gz", eid, "baseline", base, 0)))
    for rank, kind in enumerate(("miss", "hit", "refused")):
        stem = f"pair_{TIME}_{rank:02d}"
        result = _end(kind)
        if wrong_reward and rank == 0:
            result["G"] = -2.
        sha = _trace(folder/f"{stem}_steps.jsonl.gz", eid, "candidate", result,
                     0 if kind == parent_kind else rank+1)
        trial = _sign(dict(keys, policy_sha256=POLICY, candidate=proposals[rank], result=result,
                           evidence_sha256=sha, plans=[dict(t=TIME, source="candidate_once",
                                                            parameters=proposals[rank])]))
        _save(folder/f"{stem}.json", dict(keys, schema="v4r-recovery-pair/1",
              parent_policy_sha256=POLICY, candidate_plan=trial["candidate"], trial=trial,
              candidate=result, baseline=base, advantage=result["G"]-base["G"],
              rescued=result["hit"] and not base["hit"], lost=base["hit"] and not result["hit"]))
    return dict(experiment_id=eid, parent_policy_sha256=POLICY)


def test_failure_zero_and_missing_are_distinct(tmp_path):
    keys = _archive(tmp_path)
    summary, rows = audit_outcomes(tmp_path, **keys)
    assert summary["status"] == "PARTIAL" and summary["requested_states"] == 2
    assert summary["state_counts"] == {"PARENT_NOT_RUN": 1, "PARTIAL_CERTIFICATION": 1}
    assert [r["advantage"] for r in rows] == [0., 1.5, -3.5, None, None]
    assert [r["execution_changed"] for r in rows] == [False, True, True, None, None]
    stats = summary["by_checkpoint"][str(TIME)]
    all_pairs = stats["all_measured_pairs"]
    assert [all_pairs[k] for k in ("positive", "zero", "negative")] == [1, 1, 1]
    assert all_pairs["changed_plan_but_same_trace"] == 1
    assert all_pairs["candidate_categories"]["CERTIFICATION_REJECTED"] == 1
    assert stats["unmeasured_rank0"] == 1 and stats["fixed_rank0"]["rescued"] == 0
    assert stats["best_observed_posthoc"]["rescued"] == 1
    assert stats["fully_measured_states"] == 0


def test_lost_and_incomplete_trial(tmp_path):
    keys = _archive(tmp_path, parent_kind="hit")
    path = tmp_path / "cases" / CASE["case_id"] / f"pair_{TIME}_00.json"
    summary, _ = audit_outcomes(tmp_path, **keys)
    assert summary["by_checkpoint"][str(TIME)]["fixed_rank0"]["lost"] == 1
    path.unlink()
    summary, rows = audit_outcomes(tmp_path, **keys)
    stats = summary["by_checkpoint"][str(TIME)]
    assert rows[0]["status"] == "UNRESOLVED_EVIDENCE" and rows[0]["advantage"] is None
    assert stats["fixed_rank0"]["mean_advantage"] is None
    assert stats["best_observed_on_fixed_support"]["measured"] == 0
    assert stats["best_observed_posthoc"]["measured"] == 1


@pytest.mark.parametrize("field", ["experiment_id", "parent_policy_sha256"])
def test_caller_pins_identity(tmp_path, field):
    keys = _archive(tmp_path)
    keys[field] = "c"*64
    with pytest.raises(ValueError, match="pinned"):
        audit_outcomes(tmp_path, **keys)


@pytest.mark.parametrize("kwargs", [{"test_open": True}, {"repeated": True}, {"wrong_state_cfg": True}])
def test_identity_failure(tmp_path, kwargs):
    with pytest.raises(ValueError):
        audit_outcomes(tmp_path, **_archive(tmp_path, **kwargs))


def test_reject_consistently_rehashed_wrong_return(tmp_path):
    # A false return even in a matching evidence archive must fail semantic validation.
    with pytest.raises(InvalidScientificOutcome, match="G disagrees"):
        audit_outcomes(tmp_path, **_archive(tmp_path, wrong_reward=True))


def test_reject_same_plan_divergence(tmp_path):
    keys = _archive(tmp_path)
    path = tmp_path / "cases" / CASE["case_id"] / f"baseline_{TIME}.json"
    baseline = json.loads(path.read_text(encoding="utf-8"))
    baseline["plans"][0]["parameters"] = [.2]*6
    _save(path, baseline)
    with pytest.raises(ValueError, match="Same-plan replay"):
        audit_outcomes(tmp_path, **keys)


def test_exclusive_output_and_read_only_evidence(tmp_path):
    source, out = tmp_path / "archive", tmp_path / "new.json"
    keys = _archive(source)
    argv = ["--input", str(source), "--experiment-id", keys["experiment_id"],
            "--parent-policy-sha256", POLICY, "--output"]
    with pytest.raises(SystemExit):
        main(argv + [str(source / "new.json")])
    main(argv + [str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["selected_cases"] == 2
    with pytest.raises(FileExistsError):
        main(argv + [str(out)])
