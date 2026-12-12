"""Scientific denominator, identity and same-state ranking checks for P2."""
from importlib.util import module_from_spec, spec_from_file_location
import gzip
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/v4r/recovery_rank_20261211/analyze.py"
spec = spec_from_file_location("recovery_rank_analysis", SCRIPT)
audit = module_from_spec(spec)
spec.loader.exec_module(audit)


def _json(path, data, *, with_id=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if with_id:
        data["id"] = audit._content_hash({k: v for k, v in data.items() if k != "id"})
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return data


def _result(G, hit, category):
    return dict(G=G, hit=hit, t_end=1200.0, failure_category=category,
                range_km=1000.0, V_end=1200.0, min_margin=0.2,
                dD_km=0.0, dV_mps=0.0, wall_s=2.0)


def _trace(path, *, experiment, policy, branch, result, snapshot=None,
           case_id=None, chosen=(0, 0), x=(0, 0)):
    metadata = dict(experiment_id=experiment, branch=branch)
    metadata["policy_sha256" if branch == "parent" else "parent_policy_sha256"] = policy
    if snapshot is not None:
        metadata["snapshot_hash"] = snapshot
    if case_id is not None:
        metadata["case_id"] = case_id
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(kind="header", metadata=metadata)]
    for t, action, state in zip((48.0, 96.0), chosen, x):
        rows.append(dict(kind="decision", before=dict(t=t, requested_w=0.2),
                         execution=dict(chosen_action=action,
                                        info=dict(CL_cmd=0.05, executed_CL_mean=0.05,
                                                  transition_started=False)),
                         x_end=[state]))
    rows.append(dict(result, kind="outcome"))
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return audit._digest(path)


def fixture(root, *, second=(-1.0, False, "COMPLETED_MISS"),
            equivalent_second=False):
    """One failed F case with two certified ranks; one unrun M case."""
    policy = "policy-a"
    manifest = dict(schema="v4r-recovery-pilot/1",
                    parent_policy=dict(content_sha256=policy), times=[48],
                    max_candidates_per_state=3,
                    selected=[dict(case=dict(case_id="ld_1_F")),
                              dict(case=dict(case_id="ld_1_M"))])
    manifest["id"] = audit._content_hash(manifest)
    experiment = manifest["id"]
    _json(root / "manifest.json", manifest, with_id=False)
    case = root / "cases/ld_1_F"
    flight = dict(t=48.0, x=[1, 2, 3])
    state = dict(experiment_id=experiment, policy_sha256=policy,
                 flight=flight, controller=dict(memory=[1]),
                 snapshot_hash=audit._content_hash(dict(snapshot=flight)))
    state["id"] = audit._content_hash(state)
    parent_result = _result(-4.0, False, "CERTIFICATION_REJECTED")
    parent_evidence = _trace(case / "parent_steps.jsonl.gz", experiment=experiment,
                             policy=policy, branch="parent", case_id="ld_1_F",
                             result=parent_result)
    _json(case / "parent.json", dict(experiment_id=experiment, case_id="ld_1_F",
                                     parent=parent_result, evidence_sha256=parent_evidence,
                                     snapshots={"48": state}))
    plans = [[float(i)] * 6 for i in (1, 2, 3)]
    tested = [dict(name=f"direction_{i}", plan=plan, complete=True, feasible=True,
                   terminal_score=float(i), t_end=1200.0, min_margin=0.1)
              for i, plan in enumerate(plans, 1)]
    tested.append(dict(name="failed_direction", plan=[4.0] * 6,
                       complete=False, feasible=False, reason="VIOLATION:mach_lo",
                       t_end=800.0, min_margin=-0.1))
    _json(case / "screen_48.json", dict(schema="v4r-nominal-recovery-screen/1",
                                         experiment_id=experiment, state_id=state["id"],
                                         snapshot_hash=state["snapshot_hash"],
                                         parent_policy_sha256=policy, certified=False,
                                         candidate_plan=plans[0], candidate_plans=plans,
                                         screening=dict(tested=tested)))
    base_result = _result(-4.0, False, "CERTIFICATION_REJECTED")
    base_evidence = _trace(case / "baseline_48_steps.jsonl.gz", experiment=experiment,
                           policy=policy, branch="baseline", snapshot=state["snapshot_hash"],
                           result=base_result)
    _json(case / "baseline_48.json", dict(experiment_id=experiment, state_id=state["id"],
                                           snapshot_hash=state["snapshot_hash"],
                                           policy_sha256=policy, candidate=None,
                                           result=base_result, evidence_sha256=base_evidence))
    for rank, (G, hit, category) in enumerate(((-1.0, False, "COMPLETED_MISS"), second)):
        candidate = _result(G, hit, category)
        evidence = _trace(case / f"pair_48_{rank:02d}_steps.jsonl.gz",
                          experiment=experiment, policy=policy, branch="candidate",
                          snapshot=state["snapshot_hash"], result=candidate,
                          chosen=(0, 1 if rank == 0 or equivalent_second else 2),
                          x=(0, 1 if rank == 0 or equivalent_second else 2))
        trial = _json(case / f"trial_{rank}.json", dict(experiment_id=experiment,
                        state_id=state["id"], snapshot_hash=state["snapshot_hash"],
                        policy_sha256=policy, candidate=plans[rank], result=candidate,
                        evidence_sha256=evidence))
        # Trial is embedded in the pair in the real evidence; the helper file is
        # only for fixture construction and is not read by the analyzer.
        (case / f"trial_{rank}.json").unlink()
        _json(case / f"pair_48_{rank:02d}.json", dict(schema="v4r-recovery-pair/1",
              experiment_id=experiment, state_id=state["id"],
              snapshot_hash=state["snapshot_hash"], parent_policy_sha256=policy,
              candidate_plan=plans[rank], baseline=base_result, candidate=candidate,
              trial=trial, advantage=G - base_result["G"], rescued=hit, lost=False))
    return case


def test_partial_denominator_and_within_state_inversion(tmp_path):
    fixture(tmp_path, second=(1.0, True, "COMPLETED_HIT"))
    summary, rows = audit.analyze(tmp_path)
    assert summary["status"] == "PARTIAL"
    assert (summary["selected_cases"], summary["parent_cases"],
            summary["screened_states"]) == (2, 1, 1)
    assert (summary["nominal_tested"], summary["nominal_eligible"],
            summary["retained_candidates"], summary["certified_candidates"],
            summary["uncertified_retained"]) == (4, 3, 3, 2, 1)
    assert summary["fixed_rank0_at_48"]["positive"] == 1
    assert summary["fixed_rank0_at_48"]["rescued"] == 0
    assert summary["distinct_rescued_cases"] == 1  # post-hoc rank 1, not fixed rank 0
    assert summary["within_state_rank_comparisons"] == {"discordant": 1}
    assert summary["per_state"][0]["rank0_regret_is_exhaustive"] is False
    assert summary["per_state"][0]["rank0_observed_regret"] == 2.0
    assert [r["status"] for r in rows] == ["CERTIFIED", "CERTIFIED",
                                            "RETAINED_UNCERTIFIED", "NOMINAL_NOT_RETAINED"]
    assert rows[0]["first_chosen_difference_s"] == 96.0
    assert rows[0]["first_x_end_difference_s"] == 96.0


def test_incomplete_attempt_is_not_zero_advantage(tmp_path):
    case = fixture(tmp_path)
    (case / "pair_48_01.json").unlink()
    summary, rows = audit.analyze(tmp_path)
    assert summary["certified_candidates"] == 1
    assert summary["uncertified_retained"] == 2
    assert len(summary["unresolved_attempts"]) == 1
    assert rows[1]["status"] == "UNRESOLVED_EVIDENCE"
    assert "advantage" not in rows[1]


def test_pair_outcome_must_match_certified_evidence(tmp_path):
    case = fixture(tmp_path, second=(1.0, True, "COMPLETED_HIT"))
    path = case / "pair_48_01.json"
    pair = json.loads(path.read_text(encoding="utf-8"))
    pair["candidate"]["G"] = 0.5
    pair["trial"]["result"]["G"] = 0.5
    pair["advantage"] = 4.5
    pair["trial"]["id"] = audit._content_hash({k: v for k, v in pair["trial"].items() if k != "id"})
    _json(path, pair)
    with pytest.raises(ValueError, match="Evidence outcome mismatch"):
        audit.analyze(tmp_path)


def test_certified_tie_and_execution_equivalence(tmp_path):
    fixture(tmp_path, equivalent_second=True)
    summary, rows = audit.analyze(tmp_path)
    assert summary["within_state_rank_comparisons"] == {"certified_tie": 1}
    assert summary["executed_trace_equivalent_candidate_pairs"] == [
        {"case_id": "ld_1_F", "time_s": 48, "ranks": [0, 1]}]
    assert rows[0]["advantage"] == rows[1]["advantage"] == 3.0


def test_zero_advantage_is_explicit(tmp_path):
    fixture(tmp_path, second=(-4.0, False, "CERTIFICATION_REJECTED"))
    _, rows = audit.analyze(tmp_path)
    assert rows[1]["status"] == "CERTIFIED"
    assert rows[1]["advantage"] == 0.0
    assert rows[1]["sign"] == "zero"


def test_expanded_schema_before_flights_is_partial(tmp_path):
    manifest = dict(schema="v4r-recovery-expanded/1",
                    parent_policy=dict(content_sha256="policy-a"), times=[48, 384, 576],
                    max_candidates_per_state=6,
                    selected=[dict(case=dict(case_id="ld_1_F")),
                              dict(case=dict(case_id="ld_1_M"))])
    manifest["id"] = audit._content_hash(manifest)
    _json(tmp_path / "manifest.json", manifest, with_id=False)
    summary, rows = audit.analyze(tmp_path)
    assert summary["status"] == "PARTIAL"
    assert summary["selected_cases"] == 2
    assert summary["parent_cases"] == 0
    assert summary["screened_states"] == 0
    assert rows == []


def test_strict_json_and_immutable_report(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        audit._decode('{"x":1,"x":2}')
    with pytest.raises(ValueError, match="Nonfinite"):
        audit._decode('{"x":1e309}')
    destination = tmp_path / "report.txt"
    audit._write_once(destination, "first\n")
    audit._write_once(destination, "first\n")
    with pytest.raises(FileExistsError):
        audit._write_once(destination, "changed\n")
