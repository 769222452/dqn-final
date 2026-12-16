"""Read-only audit of immutable training recovery archives.

``audit_outcomes(root, experiment_id=..., parent_policy_sha256=...)`` returns
(summary, rows). The caller pins both identifiers before opening outcomes.
Each certified comparison applies only to its original archive and state.
Never join a measured result to a teacher label by case ID alone.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from experiments.v4r.recovery_rank_20261211 import analyze as ranks
from target_rl.plan_identity import content_hash
from target_rl.v4r.validation import validate_outcome


def _verify_manifest(manifest, experiment_id, policy):
    if (manifest["id"] != experiment_id
            or manifest["parent_policy"]["content_sha256"] != policy
            or not re.fullmatch(r"[0-9a-f]{64}", policy)
            or manifest.get("final_test_opened") is not False
            or manifest.get("schema") not in ("v4r-recovery-pilot/1", "v4r-recovery-expanded/1")):
        raise ValueError("Expected a pinned recovery training archive and frozen parent")
    if (content_hash(manifest["resolved_config"]) != manifest["config_sha256"]
            or manifest.get("selection_sha256", content_hash(manifest["selected"]))
            != content_hash(manifest["selected"])):
        raise ValueError("Configuration or selection digest mismatch")
    # Reject invalid case paths and inconsistent disturbance groups before opening any traces.
    cases, scenarios = {}, {}
    for entry in manifest["selected"]:
        case = entry["case"]
        cid, sc = case["case_id"], case["scenario"]
        sid = case["scenario_id"]
        if (not re.fullmatch(r"ld_[0-9]+_[FM]", cid) or cid in cases
                or case.get("target_id", case["target"]["name"]) != case["target"]["name"]
                or type(sc["seed"]) is not int or cid != f"ld_{sc['seed']}_{cid[-1]}"
                or sid != f"{sc['level']}_{sc['seed']}"
                or scenarios.setdefault(sid, sc) != sc):
            raise ValueError("Duplicate or inconsistent case identity")
        cases[cid] = case
    return cases


def _terminal(row, case, cfg):
    sc, target = case["scenario"], case["target"]
    expected = dict(seed=sc["seed"], level=sc["level"], target=target["name"],
                    target_range_km=target["range_km"], target_speed_mps=target["speed_mps"])
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("Terminal from a different scenario or target")
    validate_outcome(row, context=case["case_id"], cfg=cfg)


def _check_state(state, case, manifest):
    flight = state["flight"]
    if (state["schema"] != "v4r-recovery-branch/1"
            or state["config_sha256"] != manifest["config_sha256"]
            or flight["schema"] != "plan-flight-state/1"
            or any(flight[k] != case[k] for k in ("scenario", "target"))
            or not {"u", "cycles", "next_cycle"} <= state["controller"].keys()):
        raise ValueError("Snapshot has inconsistent case, config or controller identity")


def _baseline_plan(baseline, time_s):
    first = baseline["plans"][0]
    plan = first["parameters"]
    if (first["t"] != time_s or first["source"] != "frozen_parent"
            or not isinstance(plan, list) or len(plan) != 6
            or not all(type(x) in (int, float) and math.isfinite(x) for x in plan)):
        raise ValueError("Invalid baseline plan at checkpoint")
    return plan


def _stats(measured):
    """Counts are over measured pairs. A missing outcome never supplies a zero."""
    return dict(measured=len(measured),
                positive=sum(r["advantage"] > 0 for r in measured),
                zero=sum(r["advantage"] == 0 for r in measured),
                negative=sum(r["advantage"] < 0 for r in measured),
                mean_advantage=(math.fsum(r["advantage"] for r in measured) / len(measured)
                                if measured else None),
                rescued=sum(r["rescued"] for r in measured),
                lost=sum(r["lost"] for r in measured),
                baseline_categories=dict(Counter(r["baseline_category"] for r in measured)),
                candidate_categories=dict(Counter(r["candidate_category"] for r in measured)),
                changed_plan_but_same_trace=sum(r["plan_changed"] and not r["execution_changed"]
                                                for r in measured),
                same_chosen_and_end_states=sum(r["same_chosen_actions_and_x_end_as_baseline"]
                                               for r in measured))


def _panel(rows, requested):
    """Compare fixed first rank and best measured candidate separately by checkpoint."""
    measured = [r for r in rows if r["status"] == "CERTIFIED"]
    fixed = [r for r in measured if r["rank"] == 0]
    by_state = defaultdict(list)
    for r in measured:
        by_state[r["state_id"]].append(r)
    best = [min(group, key=lambda r: (-r["candidate_G"], r["rank"]))
            for group in by_state.values()]
    common = [r for r in best if any(x["rank"] == 0 for x in by_state[r["state_id"]])]
    return dict(requested_states=requested, fixed_rank0=_stats(fixed),
                unmeasured_rank0=requested-len(fixed), best_observed_posthoc=_stats(best),
                best_observed_on_fixed_support=_stats(common),
                fully_measured_states=sum(r["state_status"] == "FULLY_CERTIFIED" for r in best),
                all_measured_pairs=_stats(measured))


def audit_outcomes(root: str | Path, *, experiment_id: str, parent_policy_sha256: str):
    """Audit pairs, full traces and case outcomes. Return nulls for unmeasured rows.

    For every manifest checkpoint, include each nominal candidate (retained
    or not), or one placeholder if no candidate was recorded. Panel counts
    are by state. Multiple checkpoints for a case never count as multiple
    independent cases or a sum of gains.
    """
    reader = ranks.Reader(root)
    manifest = reader.json("manifest.json")
    cases = _verify_manifest(manifest, experiment_id, parent_policy_sha256)
    cfg = manifest["resolved_config"]
    # The existing reader checks record and snapshot hashes, proposed plan,
    # trial/baseline identity, whole-trace continuity, parent replay, and ranking.
    raw, candidates = ranks.analyze(root)
    if raw["experiment_id"] != experiment_id:
        raise ValueError("Archive changed during audit")
    grouped = defaultdict(list)
    for row in candidates:
        grouped[row["case_id"], row["time_s"]].append(row)
    states = {(s["case_id"], s["time_s"]): s["status"] for s in raw["per_state"]}
    rows, state_counts, seen = [], Counter(), set()
    for case_summary in raw["per_case"]:
        cid = case_summary["case_id"]
        case = cases[cid]
        folder = f"cases/{cid}"
        parent = None
        if case_summary["status"] == "PARENT_RUN":
            parent = reader.json(f"{folder}/parent.json")
            _terminal(parent["parent"], case, cfg)
        for t in manifest["times"]:
            state = parent["snapshots"].get(str(t)) if parent else None
            if state:
                _check_state(state, case, manifest)
                if state["id"] in seen:
                    raise ValueError("Duplicate state")
                seen.add(state["id"])
            state_status = states[cid, t] if parent else case_summary["status"]
            state_counts[state_status] += 1
            # A baseline can legitimately exist with no measured alternatives.
            baseline = first_plan = None
            baseline_file = f"{folder}/baseline_{t}.json"
            if reader.exists(baseline_file):
                baseline = reader.json(baseline_file)
                _terminal(baseline["result"], case, cfg)
                first_plan = _baseline_plan(baseline, t)
            for item in grouped.get((cid, t), [None]):
                record = dict(case_id=cid, time_s=t, stratum=cid[-1], scenario_id=case["scenario_id"],
                              experiment_id=experiment_id, parent_policy_sha256=parent_policy_sha256,
                              state_status=state_status, status=state_status, rank=None,
                              state_id=state["id"] if state else None,
                              snapshot_hash=state["snapshot_hash"] if state else None,
                              baseline_id=baseline["id"] if baseline else None, pair_id=None,
                              baseline_plan_sha256=content_hash(first_plan) if baseline else None,
                              candidate_plan_sha256=None, advantage=None, sign=None,
                              baseline_G=baseline["result"]["G"] if baseline else None,
                              baseline_hit=baseline["result"]["hit"] if baseline else None,
                              candidate_G=None, candidate_hit=None, plan_changed=None,
                              rescued=None, lost=None, execution_changed=None)
                if item:
                    record.update(item)
                if record["status"] == "CERTIFIED":
                    pair = reader.json(f"{folder}/pair_{t}_{record['rank']:02d}.json")
                    _terminal(pair["candidate"], case, cfg)
                    if (content_hash(pair["baseline"]) != content_hash(baseline["result"])
                            or content_hash(pair["candidate"]) != content_hash(pair["trial"]["result"])):
                        raise ValueError("Inconsistent embedded baseline or candidate")
                    delta = pair["candidate"]["G"] - baseline["result"]["G"]
                    if pair["advantage"] != delta:
                        raise ValueError("Reported gain differs from recorded return difference")
                    same = record["same_chosen_actions_and_x_end_as_baseline"]
                    plan = pair["candidate_plan"]
                    if (not isinstance(plan, list) or len(plan) != 6
                            or not all(type(x) in (int, float) and math.isfinite(x) for x in plan)):
                        raise ValueError("Invalid measured plan")
                    if first_plan == plan and (not same or any(pair["baseline"][k] != pair["candidate"][k]
                            for k in ("hit", "G", "t_end", "reason", "failure_category"))):
                        raise ValueError("Same-plan replay differs from baseline")
                    if same and pair["candidate"]["reason"] == pair["baseline"]["reason"] == "END" and delta:
                        raise ValueError("Same executed states have different completed returns")
                    record.update(pair_id=pair["id"], execution_changed=not same,
                                  plan_changed=first_plan != plan,
                                  candidate_plan_sha256=content_hash(pair["candidate_plan"]))
                rows.append(record)
    if any(raw["input_file_sha256"].get(path) != h for path, h in reader.hashes.items()):
        raise ValueError("Changed source evidence")
    summary = dict(schema="v4r-outcome-pairs/1", experiment_id=experiment_id,
                   parent_policy_sha256=parent_policy_sha256, config_sha256=manifest["config_sha256"],
                   status=raw["status"], selected_cases=len(cases),
                   requested_states=sum(state_counts.values()), state_counts=dict(state_counts),
                   candidate_statuses=dict(Counter(r["status"] for r in candidates)),
                   unresolved_attempts=raw["unresolved_attempts"],
                   input_file_sha256=raw["input_file_sha256"],
                   by_checkpoint={str(t): _panel([r for r in rows if r["time_s"] == t], len(cases))
                                  for t in manifest["times"]})
    return summary, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--parent-policy-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New, separate JSON file")
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(args.input.resolve()):
        parser.error("Evidence must remain read-only")
    summary, rows = audit_outcomes(args.input, experiment_id=args.experiment_id,
                                   parent_policy_sha256=args.parent_policy_sha256)
    body = json.dumps(dict(summary=summary, rows=rows), sort_keys=True,
                      ensure_ascii=False, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(body + "\n")


if __name__ == "__main__":
    main()
