"""Read-only, same-snapshot audit of nominal recovery ranks and certified returns.

This diagnostic never runs a flight or trains/selects a policy. Missing certified
branches stay missing; a good nominal prediction is never treated as a label.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.v4r.recovery_expanded_20261211.record_integrity import (
    END_S, Timeline, check_case_files, check_snapshots, number)


SCHEMA = "v4r-recovery-rank-audit/2"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid(token):
    raise ValueError(f"Nonfinite JSON number: {token}")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        _invalid(token)
    return value


def _decode(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid,
                      parse_float=_finite_float)


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _content_hash(value):
    body = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


class Reader:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.hashes = {}
        self.traces = {}

    def path(self, relative):
        path = (self.root / relative).resolve()
        try:
            path.relative_to(self.root)
        except ValueError:
            raise ValueError(f"Input path escapes evidence root: {relative}")
        return path

    def exists(self, relative):
        return self.path(relative).is_file()

    def hash(self, relative):
        path = self.path(relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        key = path.relative_to(self.root).as_posix()
        if key not in self.hashes:
            self.hashes[key] = _digest(path)
        return self.hashes[key]

    def json(self, relative, *, record=True):
        path = self.path(relative)
        value = _decode(path.read_text(encoding="utf-8"))
        self.hash(relative)
        if record:
            if not isinstance(value, dict) or value.get("id") != _content_hash(
                    {k: v for k, v in value.items() if k != "id"}):
                raise ValueError(f"Content identity mismatch: {relative}")
        return value

    def trace(self, relative, *, experiment, policy, branch, snapshot=None, state=None,
              case_id=None, result=None, expected_sha=None):
        key = str(relative).replace("\\", "/")
        if key not in self.traces:
            self.hash(key)
            decisions, outcome, header = [], None, None
            with gzip.open(self.path(key), "rt", encoding="utf-8") as stream:
                for line in stream:
                    item = _decode(line)
                    kind = item.get("kind")
                    if header is None:
                        if kind != "header":
                            raise ValueError(f"Missing evidence header: {key}")
                        header = item
                        timeline = Timeline.from_header(
                            header, 0 if state is None else state['attributes']['t'], state)
                        continue
                    if outcome is not None:
                        raise ValueError(f"Evidence after outcome: {key}")
                    if kind == "outcome":
                        outcome = item
                        timeline.finish(item.get("t_end"), item)
                    elif kind == "decision":
                        timeline.observe(item)
                        execution = item.get("execution") or {}
                        info = execution.get("info") or {}
                        decisions.append(dict(t=float(item["before"]["t"]),
                                              chosen=execution.get("chosen_action"),
                                              x_end=item["x_end"],
                                              CL_cmd=info.get("CL_cmd"),
                                              executed_CL=info.get("executed_CL_mean"),
                                              requested_w=item["before"].get("requested_w"),
                                              transition_started=bool(info.get("transition_started"))))
                    else:
                        raise ValueError(f"Unexpected evidence row in {key}")
            if outcome is None:
                raise ValueError(f"Missing evidence outcome: {key}")
            trace = (header, outcome, decisions)
            # A baseline is reused by up to six candidates. Parent and
            # candidate timelines are consumed once; retaining every one of
            # them would grow memory with the full 504-suffix expansion.
            if branch == "baseline":
                self.traces[key] = trace
        else:
            trace = self.traces[key]
        header, outcome, decisions = trace
        meta = header["metadata"]
        required = dict(experiment_id=experiment, branch=branch)
        required["policy_sha256" if branch == "parent" else "parent_policy_sha256"] = policy
        if snapshot is not None:
            required["snapshot_hash"] = snapshot
        if case_id is not None:
            required["case_id"] = case_id
        if any(meta.get(k) != v for k, v in required.items()):
            raise ValueError(f"Evidence metadata mismatch: {key}")
        if expected_sha is not None and self.hash(key) != expected_sha:
            raise ValueError(f"Evidence SHA-256 mismatch: {key}")
        if result is not None:
            allowed = {"COMPLETED_HIT", "COMPLETED_MISS", "PHYSICAL_CONSTRAINT_VIOLATION",
                       "AERODYNAMIC_MODEL_DOMAIN_EXIT", "CERTIFICATION_REJECTED",
                       "EXECUTION_REJECTED"}
            if (result.get("failure_category") not in allowed or type(result.get("hit")) is not bool
                    or not number(result.get("G")) or not number(result.get("wall_s"))
                    or result["wall_s"] < 0
                    or any(not number(result.get(k)) for k in ("range_km", "V_end", "dD_km", "dV_mps"))
                    or (result.get("min_margin") is not None and not number(result["min_margin"]))):
                raise ValueError(f"Invalid scientific terminal: {key}")
            for field in ("G", "hit", "t_end", "reason", "failure_category", "range_km",
                          "V_end", "min_margin", "dD_km", "dV_mps", "evidence_stats"):
                if field not in result or outcome.get(field) != result[field]:
                    raise ValueError(f"Evidence outcome mismatch ({field}): {key}")
        return decisions


def _sign(value):
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def _first_difference(left, right, field):
    a, b = ({row["t"]: row for row in rows} for rows in (left, right))
    for t in sorted(a.keys() | b.keys()):
        if t not in a or t not in b or a[t][field] != b[t][field]:
            return t
    return None


def _mean_first_window(rows, start, field):
    window = [row for row in rows if start <= row["t"] < start + 48]
    if [row["t"] for row in window] != [float(t) for t in range(start, start + 48, 3)]:
        return None
    values = [row[field] for row in window]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        return None
    return sum(values) / len(values)


def _action_diagnostic(base_trace, trial_trace, start):
    result = {f"first_{field}_difference_s": _first_difference(base_trace, trial_trace, field)
              for field in ("chosen", "x_end", "CL_cmd", "executed_CL", "requested_w")}
    result["first_x_end_difference_s_is_decision_start"] = True
    result["baseline_first_48s_decisions"] = sum(start <= row["t"] < start + 48
                                                 for row in base_trace)
    result["candidate_first_48s_decisions"] = sum(start <= row["t"] < start + 48
                                                  for row in trial_trace)
    for field in ("CL_cmd", "executed_CL", "requested_w"):
        left = _mean_first_window(base_trace, start, field)
        right = _mean_first_window(trial_trace, start, field)
        result[f"first_48s_delta_mean_{field}"] = right - left if left is not None and right is not None else None
    result["baseline_first_48s_transition_starts"] = sum(
        row["transition_started"] for row in base_trace if start <= row["t"] < start + 48)
    result["candidate_first_48s_transition_starts"] = sum(
        row["transition_started"] for row in trial_trace if start <= row["t"] < start + 48)
    result["same_chosen_actions_and_x_end_as_baseline"] = _trace_signature(base_trace) == _trace_signature(trial_trace)
    result["candidate_executed_trace_sha256"] = _trace_signature(trial_trace)
    return result


def _trace_signature(rows):
    return _content_hash([[row["t"], row["chosen"], row["x_end"]] for row in rows])


def _group_stats(rows):
    signs = Counter(row["sign"] for row in rows)
    return dict(candidates=len(rows), positive=signs["positive"], zero=signs["zero"],
                negative=signs["negative"], rescued=sum(row["rescued"] for row in rows),
                lost=sum(row["lost"] for row in rows),
                physical_violations=sum(row["candidate_category"] == "PHYSICAL_CONSTRAINT_VIOLATION"
                                        for row in rows))


def analyze(root):
    reader = Reader(root)
    manifest = reader.json("manifest.json")
    if manifest.get("schema") not in ("v4r-recovery-pilot/1", "v4r-recovery-expanded/1"):
        raise ValueError("Not a V4R recovery pilot or expanded evidence manifest")
    experiment = manifest["id"]
    policy = manifest["parent_policy"]["content_sha256"]
    times = manifest["times"]
    if (not isinstance(times, list) or not times
            or any(type(t) is not int or t % 48 or not 0 <= t < END_S for t in times)
            or times != sorted(set(times))
            or type(manifest.get("max_candidates_per_state")) is not int
            or manifest["max_candidates_per_state"] < 1):
        raise ValueError("Invalid or duplicate checkpoint times or invalid candidate limit")
    selected = {entry["case"]["case_id"]: entry for entry in manifest["selected"]}
    if len(selected) != len(manifest["selected"]) or not selected:
        raise ValueError("Duplicate or empty selected-case list")
    if any(cid.rsplit("_", 1)[-1] not in ("F", "M") for cid in selected):
        raise ValueError("Invalid F/M case id")
    cases_root = reader.path("cases")
    if cases_root.is_dir() and set(p.name for p in cases_root.iterdir() if p.is_dir()) - set(selected):
        raise ValueError("Unselected case directory in evidence")

    candidates, states, cases = [], [], []
    unresolved = []
    for cid in sorted(selected):
        folder = f"cases/{cid}"
        stratum = cid.rsplit("_", 1)[-1]
        parent_file = f"{folder}/parent.json"
        if not reader.exists(parent_file):
            check_case_files(reader.path(folder), {})
            partial = f"{folder}/parent_steps.jsonl.gz"
            if reader.exists(partial):
                reader.hash(partial)
                unresolved.append(partial)
            cases.append(dict(case_id=cid, stratum=stratum,
                              status="PARENT_UNRESOLVED" if reader.exists(partial) else "PARENT_NOT_RUN",
                              parent_hit=None, certified_candidates=0, any_rescue=False, any_loss=False))
            continue
        parent = reader.json(parent_file)
        if parent["experiment_id"] != experiment or parent["case_id"] != cid:
            raise ValueError(f"Parent identity mismatch: {cid}")
        parent_trace = reader.trace(f"{folder}/parent_steps.jsonl.gz", experiment=experiment, policy=policy,
                                    branch="parent", case_id=cid, result=parent["parent"],
                                    expected_sha=parent["evidence_sha256"])
        check_snapshots(parent, times, {r["t"] for r in parent_trace})
        if "reachability_sha256" in parent:
            if reader.hash(f"{folder}/parent_reachability.json") != parent["reachability_sha256"]:
                raise ValueError(f"Parent reachability evidence mismatch: {cid}")
        registered = {}
        case_rows = []
        for t in times:
            state = parent["snapshots"].get(str(t))
            if state is None:
                states.append(dict(case_id=cid, stratum=stratum, time_s=t,
                                   status="NOT_REACHED", nominal_tested=0,
                                   retained=0, certified=0))
                continue
            if (state.get("experiment_id") != experiment or state.get("policy_sha256") != policy
                    or state.get("id") != _content_hash({k: v for k, v in state.items() if k != "id"})
                    or state.get("snapshot_hash") != _content_hash({"snapshot": state["flight"]})):
                raise ValueError(f"Snapshot identity mismatch: {cid} at {t}")
            screen_file = f"{folder}/screen_{t}.json"
            if not reader.exists(screen_file):
                states.append(dict(case_id=cid, stratum=stratum, time_s=t,
                                   status="SCREEN_NOT_RUN", nominal_tested=None,
                                   retained=None, certified=0))
                continue
            screen = reader.json(screen_file)
            if (screen.get("schema") != "v4r-nominal-recovery-screen/1"
                    or screen.get("experiment_id") != experiment
                    or screen.get("state_id") != state["id"]
                    or screen.get("snapshot_hash") != state["snapshot_hash"]
                    or screen.get("parent_policy_sha256") != policy
                    or screen.get("certified") is not False):
                raise ValueError(f"Screen identity mismatch: {cid} at {t}")
            tested = screen["screening"]["tested"]
            if len({_content_hash(item["plan"]) for item in tested}) != len(tested):
                raise ValueError(f"Duplicate nominal candidate plan: {cid} at {t}")
            if len({item["name"] for item in tested}) != len(tested):
                raise ValueError(f"Duplicate nominal candidate name: {cid} at {t}")
            eligible = sorted((item for item in tested if item.get("complete") is True
                               and item.get("feasible") is True and "terminal_score" in item),
                              key=lambda item: (item["terminal_score"], item["name"]))
            if any(not number(item["terminal_score"]) or item["terminal_score"] < 0 for item in eligible):
                raise ValueError(f"Negative squared terminal score: {cid} at {t}")
            retained = eligible[:manifest["max_candidates_per_state"]]
            registered[t] = len(retained)
            if screen["candidate_plans"] != [item["plan"] for item in retained] or \
                    screen["candidate_plan"] != (retained[0]["plan"] if retained else None):
                raise ValueError(f"Frozen nominal ordering mismatch: {cid} at {t}")
            baseline_file = f"{folder}/baseline_{t}.json"
            baseline_trace = None
            baseline = None
            if reader.exists(baseline_file):
                baseline = reader.json(baseline_file)
                if (baseline.get("experiment_id") != experiment or baseline.get("state_id") != state["id"]
                        or baseline.get("snapshot_hash") != state["snapshot_hash"]
                        or baseline.get("policy_sha256") != policy or baseline.get("candidate") is not None):
                    raise ValueError(f"Baseline identity mismatch: {cid} at {t}")
                baseline_trace = reader.trace(f"{folder}/baseline_{t}_steps.jsonl.gz",
                                              experiment=experiment, policy=policy,
                                              branch="baseline", snapshot=state["snapshot_hash"], state=state["flight"],
                                              result=baseline["result"],
                                              expected_sha=baseline["evidence_sha256"])
                if any(baseline["result"][field] != parent["parent"][field]
                       for field in ("G", "hit", "t_end", "reason", "failure_category", "range_km", "V_end")):
                    raise ValueError(f"Baseline terminal differs from parent: {baseline_file}")
                if baseline_trace != [r for r in parent_trace if r["t"] >= t]:
                    raise ValueError(f"Baseline decision sequence differs from parent: {baseline_file}")
            elif reader.exists(f"{folder}/baseline_{t}_steps.jsonl.gz"):
                partial = f"{folder}/baseline_{t}_steps.jsonl.gz"
                reader.hash(partial)
                unresolved.append(partial)
            observed = []
            for item in tested:
                rank = next((i for i, candidate in enumerate(retained)
                             if candidate["plan"] == item["plan"]), None)
                row = dict(case_id=cid, stratum=stratum, time_s=t, name=item["name"],
                           nominal_complete=item["complete"], nominal_feasible=item["feasible"],
                           nominal_reason=item.get("reason"), nominal_t_end=item.get("t_end"),
                           nominal_min_margin=item.get("min_margin"),
                           nominal_score=item.get("terminal_score"), rank=rank,
                           status="NOMINAL_NOT_RETAINED" if rank is None else "RETAINED_UNCERTIFIED")
                if rank is not None:
                    pair_file = f"{folder}/pair_{t}_{rank:02d}.json"
                    evidence_file = f"{folder}/pair_{t}_{rank:02d}_steps.jsonl.gz"
                    if reader.exists(pair_file):
                        if baseline is None:
                            raise ValueError(f"Pair without baseline: {pair_file}")
                        pair = reader.json(pair_file)
                        trial = pair["trial"]
                        if (pair.get("schema") != "v4r-recovery-pair/1"
                                or pair.get("experiment_id") != experiment
                                or pair.get("state_id") != state["id"]
                                or pair.get("snapshot_hash") != state["snapshot_hash"]
                                or pair.get("parent_policy_sha256") != policy
                                or pair.get("candidate_plan") != item["plan"]
                                or pair.get("baseline") != baseline["result"]
                                or pair.get("candidate") != trial.get("result")
                                or trial.get("candidate") != item["plan"]
                                or not trial.get("plans")
                                or trial["plans"][0].get("parameters") != item["plan"]
                                or trial["plans"][0].get("t") != t
                                or trial["plans"][0].get("source") != "candidate_once"
                                or trial.get("state_id") != state["id"]
                                or trial.get("experiment_id") != experiment
                                or trial.get("policy_sha256") != policy
                                or trial.get("snapshot_hash") != state["snapshot_hash"]):
                            raise ValueError(f"Pair identity mismatch: {pair_file}")
                        if trial.get("id") != _content_hash({k: v for k, v in trial.items() if k != "id"}):
                            raise ValueError(f"Trial identity mismatch: {pair_file}")
                        advantage = pair["candidate"]["G"] - pair["baseline"]["G"]
                        if (not math.isfinite(advantage) or not number(pair.get("advantage"))
                                or abs(pair["advantage"] - advantage) > 1e-12
                                or pair["rescued"] is not (pair["candidate"]["hit"] and not pair["baseline"]["hit"])
                                or pair["lost"] is not (pair["baseline"]["hit"] and not pair["candidate"]["hit"])):
                            raise ValueError(f"Certified return mismatch: {pair_file}")
                        trial_trace = reader.trace(evidence_file, experiment=experiment, policy=policy,
                                                    branch="candidate", snapshot=state["snapshot_hash"], state=state["flight"],
                                                   result=pair["candidate"],
                                                   expected_sha=trial["evidence_sha256"])
                        row.update(status="CERTIFIED", baseline_G=pair["baseline"]["G"],
                                   candidate_G=pair["candidate"]["G"], advantage=advantage,
                                   sign=_sign(advantage), baseline_hit=pair["baseline"]["hit"],
                                   candidate_hit=pair["candidate"]["hit"],
                                   rescued=pair["rescued"], lost=pair["lost"],
                                   baseline_category=pair["baseline"]["failure_category"],
                                   candidate_category=pair["candidate"]["failure_category"],
                                   baseline_min_margin=pair["baseline"]["min_margin"],
                                   candidate_min_margin=pair["candidate"]["min_margin"],
                                   candidate_wall_s=pair["candidate"]["wall_s"])
                        row.update(_action_diagnostic(baseline_trace, trial_trace, t))
                        observed.append(row)
                    elif reader.exists(evidence_file):
                        row["status"] = "UNRESOLVED_EVIDENCE"
                        reader.hash(evidence_file)
                        unresolved.append(evidence_file)
                candidates.append(row)
            if observed and any(row["rank"] == 0 for row in observed):
                rank0 = next(row for row in observed if row["rank"] == 0)
                best = max(row["candidate_G"] for row in observed)
                observed_regret = best - rank0["candidate_G"]
            else:
                observed_regret = None
            status = ("BASELINE_MISSING" if baseline is None else
                      "NO_CANDIDATE" if not retained else
                      "FULLY_CERTIFIED" if len(observed) == len(retained) else "PARTIAL_CERTIFICATION")
            states.append(dict(case_id=cid, stratum=stratum, time_s=t,
                               status=status, nominal_tested=len(tested),
                               nominal_eligible=len(eligible), retained=len(retained),
                               certified=len(observed), rank0_observed_regret=observed_regret,
                               rank0_regret_is_exhaustive=(observed_regret is not None and
                                                           len(observed) == len(retained)),
                               observed_best_rank=(min((r["rank"] for r in observed
                                                       if r["candidate_G"] == max(x["candidate_G"] for x in observed)),
                                                       default=None))))
            case_rows.extend(observed)
        check_case_files(reader.path(folder), registered)
        cases.append(dict(case_id=cid, stratum=stratum, status="PARENT_RUN",
                          parent_hit=parent["parent"]["hit"],
                          parent_category=parent["parent"]["failure_category"],
                          certified_candidates=len(case_rows),
                          any_rescue=any(r["rescued"] for r in case_rows),
                          any_loss=any(r["lost"] for r in case_rows)))

    certified = [row for row in candidates if row["status"] == "CERTIFIED"]
    by_state = defaultdict(list)
    for row in certified:
        by_state[(row["case_id"], row["time_s"])].append(row)
    comparisons = Counter()
    comparisons_by_state = defaultdict(Counter)
    inverted = []
    equivalent = []
    for (cid, t), rows in sorted(by_state.items()):
        rows.sort(key=lambda row: row["rank"])
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if a["candidate_executed_trace_sha256"] == b["candidate_executed_trace_sha256"]:
                    equivalent.append(dict(case_id=cid, time_s=t, ranks=[a["rank"], b["rank"]]))
                if a["nominal_score"] == b["nominal_score"] and a["candidate_G"] == b["candidate_G"]:
                    kind = "both_tied"
                elif a["nominal_score"] == b["nominal_score"]:
                    kind = "nominal_tie"
                elif a["candidate_G"] == b["candidate_G"]:
                    kind = "certified_tie"
                elif ((a["nominal_score"] < b["nominal_score"]) ==
                      (a["candidate_G"] > b["candidate_G"])):
                    kind = "concordant"
                else:
                    kind = "discordant"
                    inverted.append(dict(case_id=cid, time_s=t, ranks=[a["rank"], b["rank"]],
                                         nominal_scores=[a["nominal_score"], b["nominal_score"]],
                                         certified_G=[a["candidate_G"], b["candidate_G"]]))
                comparisons[kind] += 1
                comparisons_by_state[(cid, t)][kind] += 1
    for state in states:
        state["within_state_rank_comparisons"] = dict(
            comparisons_by_state[(state["case_id"], state["time_s"])])
    fixed = [row for row in certified if row["time_s"] == 48 and row["rank"] == 0]
    stratum = {s: dict(selected_cases=sum(c["stratum"] == s for c in cases),
                       parent_cases=sum(c["stratum"] == s and c["status"] == "PARENT_RUN" for c in cases),
                       distinct_rescued_cases=sum(c["stratum"] == s and c["any_rescue"] for c in cases),
                       distinct_harmed_cases=sum(c["stratum"] == s and c["any_loss"] for c in cases),
                       fixed_rank0_at_48=_group_stats([r for r in fixed if r["stratum"] == s]),
                       rank_comparisons=dict(sum((Counter(state["within_state_rank_comparisons"])
                                                  for state in states if state["stratum"] == s), Counter())))
               for s in ("F", "M")}
    complete = (all(c["status"] == "PARENT_RUN" for c in cases) and
                all(s["status"] in ("NOT_REACHED", "FULLY_CERTIFIED", "NO_CANDIDATE") for s in states)
                and not unresolved)
    exhaustive = [by_state[s["case_id"], s["time_s"]] for s in states
                  if s["status"] == "FULLY_CERTIFIED" and s["certified"] >= 2]
    distinguishable = [rows for rows in exhaustive if len({r["candidate_G"] for r in rows}) > 1]
    mixed = [cid for (cid, _), rows in by_state.items()
             if {"positive", "negative"} <= {r["sign"] for r in rows}]
    negative = [cid for (cid, _), rows in by_state.items() if any(r["sign"] == "negative" for r in rows)]
    def rank0_best(groups):
        return sum(rows[0]["candidate_G"] == max(r["candidate_G"] for r in rows) for rows in groups)

    def scenario_count(case_ids):
        return len({cid.rsplit("_", 1)[0] for cid in case_ids})

    summary = dict(schema=SCHEMA, experiment_id=experiment,
                   input_manifest_sha256=reader.hash("manifest.json"),
                   status="COMPLETE" if complete else "PARTIAL",
                   claim="Diagnostic on selected training cases; not a deployed-policy success rate",
                   selected_cases=len(cases), parent_cases=sum(c["status"] == "PARENT_RUN" for c in cases),
                   reached_states=sum(s["status"] != "NOT_REACHED" for s in states),
                   screened_states=sum(s["status"] in ("FULLY_CERTIFIED", "PARTIAL_CERTIFICATION",
                                                       "BASELINE_MISSING", "NO_CANDIDATE")
                                       for s in states),
                   nominal_tested=sum(s["nominal_tested"] or 0 for s in states),
                   nominal_eligible=sum(s.get("nominal_eligible", 0) for s in states),
                   retained_candidates=sum(s["retained"] or 0 for s in states),
                   certified_candidates=len(certified),
                   uncertified_retained=sum(row["status"] != "CERTIFIED" and row["rank"] is not None
                                            for row in candidates),
                   nominal_not_found_states=sum(s.get("retained") == 0 for s in states
                                                 if s["status"] not in ("NOT_REACHED", "SCREEN_NOT_RUN")),
                   status_counts=dict(Counter(s["status"] for s in states)),
                   all_certified_return_ties=comparisons["certified_tie"] + comparisons["both_tied"],
                   all_nominal_ties=comparisons["nominal_tie"] + comparisons["both_tied"],
                   rank_coverage=dict(exhaustive_multi_candidate_states=len(exhaustive),
                                      rank0_best_or_tied=rank0_best(exhaustive),
                                      all_returns_equal=len(exhaustive) - len(distinguishable),
                                      distinguishable_states=len(distinguishable),
                                      distinguishable_rank0_best_or_tied=rank0_best(distinguishable),
                                      negative_states=len(negative), negative_scenarios=scenario_count(negative),
                                      mixed_sign_states=len(mixed), mixed_sign_scenarios=scenario_count(mixed)),
                   fixed_rank0_at_48=_group_stats(fixed),
                   fixed_rank0_at_48_cases=len(fixed),
                   distinct_rescued_cases=sum(c["any_rescue"] for c in cases),
                   distinct_harmed_cases=sum(c["any_loss"] for c in cases),
                   by_stratum=stratum,
                   within_state_rank_comparisons=dict(comparisons),
                   multi_candidate_states=sum(len(rows) >= 2 for rows in by_state.values()),
                   rank_inversions=inverted,
                   executed_trace_equivalent_candidate_pairs=equivalent,
                   unresolved_attempts=unresolved,
                   per_case=cases, per_state=states,
                   input_file_sha256=dict(sorted(reader.hashes.items())))
    return summary, candidates


def _write_once(path, text):
    body = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() != body:
            raise FileExistsError(f"Existing analysis differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


def write_outputs(output, summary, candidates):
    output = Path(output)
    _write_once(output / "rank_analysis.json", json.dumps(summary, ensure_ascii=False,
               sort_keys=True, indent=2, allow_nan=False) + "\n")
    names = sorted({key for row in candidates for key in row})
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    writer.writerows(candidates)
    _write_once(output / "screened_candidates.csv", stream.getvalue())
    c = summary["within_state_rank_comparisons"]
    f = summary["fixed_rank0_at_48"]
    r = summary["rank_coverage"]
    lines = ["# V4R 恢复候选名义排序与真实回报诊断", "",
             f"实验身份：`{summary['experiment_id']}`。状态：`{summary['status']}`。",
             "此分析仅覆盖预选训练案例；未认证动作不记作零优势，也不代表部署策略成功率。", "",
             f"- 预选 {summary['selected_cases']} 例；父飞行 {summary['parent_cases']} 例；"
             f"已筛选 {summary['screened_states']} 个状态。",
             f"- 名义测试 {summary['nominal_tested']} 个候选，完整且路径可行"
             f" {summary['nominal_eligible']} 个，保留 {summary['retained_candidates']} 个；"
             f"认证 {summary['certified_candidates']} 个，仍未认证 {summary['uncertified_retained']} 个。",
             f"- 48 s 固定第 1 名已认证 {summary['fixed_rank0_at_48_cases']} 例："
             f"正／零／负优势 {f['positive']}／{f['zero']}／{f['negative']}，"
             f"救回／损失配对 {f['rescued']}／{f['lost']}。",
             f"- 可比较两个以上候选的状态 {summary['multi_candidate_states']} 个；"
             f"同状态排序一致 {c.get('concordant',0)} 对，逆序 {c.get('discordant',0)} 对。"
             f"真实回报并列 {summary['all_certified_return_ties']} 对，名义并列 {summary['all_nominal_ties']} 对，"
             f"其中两者都并列 {c.get('both_tied',0)} 对。",
             f"- 候选全部认证且可比较的 {r['exhaustive_multi_candidate_states']} 个状态中，"
             f"首选最优或并列 {r['rank0_best_or_tied']} 个，所有回报相同 {r['all_returns_equal']} 个。"
             f"在回报有差异的 {r['distinguishable_states']} 个状态中，首选最优或并列 "
             f"{r['distinguishable_rank0_best_or_tied']} 个。",
             f"- 负优势覆盖 {r['negative_states']} 个状态、{r['negative_scenarios']} 个场景。"
             f"同时观察到正负优势的有 {r['mixed_sign_states']} 个状态、{r['mixed_sign_scenarios']} 个场景。",
             f"- 已筛选但缺少基线的状态 {summary['status_counts'].get('BASELINE_MISSING',0)} 个，"
             f"筛选后无候选的状态 {summary['nominal_not_found_states']} 个。",
             f"- 不同名义候选产生相同完整认证动作及飞行状态序列的配对："
             f"{len(summary['executed_trace_equivalent_candidate_pairs'])}。", "",
             "排序比较只在同一完整快照内进行；每个状态的已测最佳动作仅为"
             "已认证集合内的事后潜力，不能算作在线选择成绩。", ""]
    _write_once(output / "RANK_AUDIT_ZH.md", "\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Immutable recovery evidence directory")
    parser.add_argument("--output", type=Path, required=True, help="New independent analysis directory")
    args = parser.parse_args(argv)
    source, destination = args.input.resolve(), args.output.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Analysis output must be independent from raw evidence")
    summary, candidates = analyze(source)
    write_outputs(destination, summary, candidates)
    print(json.dumps({k: summary[k] for k in
                      ("status", "selected_cases", "parent_cases", "screened_states",
                       "certified_candidates", "multi_candidate_states")}, sort_keys=True))


if __name__ == "__main__":
    main()
