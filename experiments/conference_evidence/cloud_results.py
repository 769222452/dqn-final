"""Summarise the identified 2091-shape full flights without running a controller.

Every expected case stays in the denominator. A missing, partial, or failed
flight is recorded explicitly; no 300 s or 1200 s state is extrapolated.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.with_name("conference_evidence_300s")))
from common import completion, digest, read_json, read_steps, prefix, sha  # noqa: E402
from evidence import energy, fixed_geometry, segment, trace_tables  # noqa: E402

WINDOWS = ((0, 90), (90, 300), (0, 300), (0, 1200))
CONTRASTS = (("B", "A"), ("C", "B"), ("D", "C"), ("D", "E"))
START = "F8D_01351"


def _exact_boundary(steps: list[dict], summary: dict, t: float) -> dict:
    """Read only a recorded pre/post state at the exact requested time."""
    if summary.get("t_end_s") is not None and summary["t_end_s"] < t - 1e-8:
        return {"time_s": t, "state": None, "range_km": None, "status": "STOPPED_BEFORE_BOUNDARY"}
    found = []
    for row in steps:
        if abs(row["t_start_s"] - t) < 1e-8:
            state = row.get("pre_context", {}).get("x")
            if state is not None:
                if len(state) != 4:
                    raise ValueError("INVALID_BOUNDARY_STATE")
                found.append(state)
        if abs(row["t_end_s"] - t) < 1e-8:
            # Historical commit() logs post_context at t_start. Trust it as an
            # end state only if its own timestamp agrees with the end time.
            state = row.get("state_end")
            post = row.get("post_context", {})
            if state is None and post.get("t") is not None and abs(post["t"] - t) < 1e-8:
                state = post.get("x")
            if state is not None:
                if len(state) != 4:
                    raise ValueError("INVALID_BOUNDARY_STATE")
                found.append(state)
        if abs(row["t_end_s"] - t) < 1e-8 and row.get("range_m") is not None:
            found.append([None, None, None, row["range_m"]])
    if not found and summary.get("t_end_s") == t and summary.get("range_km") is not None:
        found.append([None, None, None, summary["range_km"] * 1000])
    if not found:
        return {"time_s": t, "state": None, "range_km": None, "status": "MISSING"}
    ranges = [x[3] / 1000 for x in found]
    if max(ranges) - min(ranges) > 1e-8:
        raise ValueError("CONFLICTING_BOUNDARY_RANGE")
    states = [x for x in found if x[0] is not None]
    if len(states) > 1 and any(not np.allclose(x, states[0], rtol=0, atol=1e-8) for x in states[1:]):
        raise ValueError("CONFLICTING_BOUNDARY_STATE")
    return {"time_s": t, "state": states[0] if states else None,
            "range_km": ranges[0], "status": "STATE_RECORDED" if states else "RANGE_ONLY"}


def _phase(steps, summary, a, b, limits, g0, radius, states, slots):
    row = segment(steps, summary, a, b, limits, g0, radius, states, slots)
    left = _exact_boundary(steps, summary, a)
    right = _exact_boundary(steps, summary, b)
    row["start"], row["end"] = left, right
    row["range_increment_km"] = (right["range_km"] - left["range_km"]
                                  if row["window_status"] == "COMPLETE_RECORDED_TIME"
                                  and left["range_km"] is not None and right["range_km"] is not None else None)
    row["specific_energy_start_J_kg"] = energy(left["state"], g0, radius)
    row["specific_energy_end_J_kg"] = energy(right["state"], g0, radius)
    return row


def _reference_identity(identity: dict) -> dict:
    cfg = copy.deepcopy(identity["runtime"])
    cfg["physical"].pop("allowed_geometry_ids", None)
    cfg["physical"].pop("primary_controller", None)
    return {"source_commit": identity.get("source_commit"),
            "file_sha256": identity.get("file_sha256"), "shared_runtime": cfg}


def load_case(spec: dict, kind: str, run_root: Path, ids: list[str], mission: dict, atm: dict) -> tuple[dict, dict]:
    """Return a case record and its raw-derived plot tables; never hide errors."""
    case_id = spec["case_id"]
    path = run_root / kind / case_id
    record = {"case_id": case_id, "group": spec["group"], "scenario_id": spec["scenario_id"],
              "training_seed": spec["training_seed"], "record_status": "NOT_EXECUTED",
              "completion_category": "NOT_EXECUTED", "stop": None, "t_end_s": None,
              "range_km": None, "wall_s": None, "fixed_identity_status": "NOT_APPLICABLE",
              "identity_status": "MISSING", "source_commit": None,
              "error_type": None, "error_message": None,
              "windows": [], "raw_files": {}}
    tables = {"states": [], "slots": [], "transitions": []}
    if not path.exists():
        return record, tables
    for name in ("identity.json", "summary.json", "error.json", "steps.jsonl"):
        candidate = path / name
        if candidate.exists():
            record["raw_files"][name] = {"sha256": sha(candidate), "bytes": candidate.stat().st_size}
    try:
        identity_path, summary_path, error_path, steps_path = (path / n for n in
            ("identity.json", "summary.json", "error.json", "steps.jsonl"))
        if identity_path.exists():
            identity = read_json(identity_path)
            if identity.get("case") != spec or identity.get("kind") != kind:
                raise ValueError("CASE_IDENTITY_MISMATCH")
            record["identity_status"] = "RECORDED"
            record["source_commit"] = identity.get("source_commit")
            record["reference_identity_hash"] = digest(_reference_identity(identity))
        summary = read_json(summary_path) if summary_path.exists() else None
        error = read_json(error_path) if error_path.exists() else None
        steps = read_steps(steps_path) if steps_path.exists() else []
        if summary:
            for key in ("case_id", "group", "scenario_id", "training_seed"):
                if summary.get(key) != record[key]:
                    raise ValueError("SUMMARY_IDENTITY_MISMATCH:" + key)
            if summary.get("steps") is not None and summary["steps"] != len(steps):
                raise ValueError("SUMMARY_STEP_COUNT_MISMATCH")
            if summary.get("t_end_s", 0) > 0 and (not steps or abs(steps[-1]["t_end_s"] - summary["t_end_s"]) > 1e-8):
                raise ValueError("SUMMARY_LOG_TERMINAL_MISMATCH")
            if steps and summary.get("range_km") is not None and steps[-1].get("range_m") is not None:
                if abs(steps[-1]["range_m"] / 1000 - summary["range_km"]) > 1e-8:
                    raise ValueError("SUMMARY_LOG_RANGE_MISMATCH")
            effective = summary
            record.update({k: summary.get(k) for k in ("stop", "t_end_s", "range_km", "wall_s")})
            record["completion_category"] = completion(summary, 1200)
        else:
            # Exact recorded prefix may still be analysed after a process failure.
            end = steps[-1]["t_end_s"] if steps else 0.0
            effective = {"stop": "ENGINEERING_ERROR" if error else "INTERRUPTED", "completed": False,
                         "t_end_s": end, "range_km": steps[-1].get("range_m", 0) / 1000 if steps else None}
            record.update(stop=effective["stop"], t_end_s=end, range_km=effective["range_km"])
            record["completion_category"] = completion(effective, 1200)
        if error:
            record["error_type"] = error.get("type")
            record["error_message"] = error.get("message")
            record["record_status"] = "ENGINEERING_ERROR"
            record["completion_category"] = "ENGINEERING_ERROR"
        elif summary:
            record["record_status"] = ("COMPLETED" if record["completion_category"] == "COMPLETED_REPORTED"
                                       else "TERMINAL_FAILURE")
        else:
            record["record_status"] = "RUNNING_OR_INTERRUPTED"
        if steps:
            prefix(steps, effective, window=min(300, max(3, effective["t_end_s"])))
            states, slots, transitions = trace_tables(steps, ids, atm["g0"], atm["R_earth"])
            terminal = _exact_boundary(steps, effective, steps[-1]["t_end_s"])
            x = terminal["state"]
            if x is not None:
                states.append({"time_s": steps[-1]["t_end_s"], "height_km": x[0] / 1000,
                               "speed_mps": x[1], "gamma_deg": math.degrees(x[2]),
                               "range_km": x[3] / 1000,
                               "specific_energy_MJ_kg": energy(x, atm["g0"], atm["R_earth"]) / 1e6})
            tables = {"states": states, "slots": slots, "transitions": transitions}
            geom = fixed_geometry(steps)
            if spec["fixed"]:
                start_index = ids.index(START)
                expected = all(s.get("pre_context", {}).get("source") == start_index and
                               s.get("pre_context", {}).get("target") == start_index and
                               s.get("post_context", {}).get("source") == start_index and
                               s.get("post_context", {}).get("target") == start_index for s in steps)
                record["fixed_identity_status"] = "VERIFIED" if geom["status"] == "VERIFIED" and expected else "REFUTED_OR_UNVERIFIED"
                if summary and summary.get("fixed_geometry_verified") is not True:
                    record["fixed_identity_status"] = "REFUTED_OR_UNVERIFIED"
            record["geometry_changes_recorded"] = sum(bool(s.get("transition_started")) for s in steps)
            record["windows"] = [_phase(steps, effective, a, b, mission["limits"], atm["g0"], atm["R_earth"], states, slots)
                                 for a, b in WINDOWS]
        return record, tables
    except (ValueError, TypeError, KeyError, IndexError, OSError, EOFError, json.JSONDecodeError) as exc:
        record["record_status"] = "INVALID_OR_UNREADABLE"
        record["error_type"] = type(exc).__name__
        record["error_message"] = str(exc)
        record["windows"] = []
        return record, tables


def _pairs(plan: dict, records: list[dict]) -> tuple[list[dict], list[dict]]:
    by_id = {r["case_id"]: r for r in records}
    specs = plan["cases"]
    by_key = {(s["group"], s["scenario_id"], s["training_seed"]): s["case_id"] for s in specs}
    rows = []
    for left_group, right_group in CONTRASTS:
        for spec in specs:
            if spec["group"] != left_group:
                continue
            right_seed = spec["training_seed"] if right_group == "E" else None
            other_id = by_key.get((right_group, spec["scenario_id"], right_seed))
            for a, b in WINDOWS:
                row = {"contrast": left_group + "-" + right_group, "scenario_id": spec["scenario_id"],
                       "training_seed": spec["training_seed"], "start_s": a, "end_s": b,
                       "left_case_id": spec["case_id"], "right_case_id": other_id,
                       "left_range_km": None, "right_range_km": None,
                       "range_difference_km": None, "status": "MISSING_COUNTERPART" if not other_id else "BLOCKED"}
                if other_id:
                    left, right = by_id[spec["case_id"]], by_id[other_id]
                    lp = next((w for w in left["windows"] if (w["start_s"], w["end_s"]) == (a, b)), None)
                    rp = next((w for w in right["windows"] if (w["start_s"], w["end_s"]) == (a, b)), None)
                    reasons = []
                    if left.get("identity_status") != "VERIFIED" or right.get("identity_status") != "VERIFIED":
                        reasons.append("IDENTITY_UNVERIFIED")
                    if left_group in ("B", "E") and left["fixed_identity_status"] != "VERIFIED":
                        reasons.append("LEFT_FIXED_IDENTITY_UNVERIFIED")
                    if right_group in ("A", "B", "E") and right["fixed_identity_status"] != "VERIFIED":
                        reasons.append("RIGHT_FIXED_IDENTITY_UNVERIFIED")
                    if lp is None or rp is None or any(w["window_status"] != "COMPLETE_RECORDED_TIME" or
                                                       w["range_increment_km"] is None for w in (lp, rp) if w is not None):
                        reasons.append("MISSING_COMPLETE_WINDOW")
                    if b == 1200 and any(r["record_status"] != "COMPLETED" for r in (left, right)):
                        reasons.append("MISSION_NOT_SUCCESSFUL")
                    if not reasons:
                        row["left_range_km"] = lp["range_increment_km"]
                        row["right_range_km"] = rp["range_increment_km"]
                        row["range_difference_km"] = row["left_range_km"] - row["right_range_km"]
                        row["status"] = "VALID_PAIRED_OBSERVATION"
                    else:
                        row["status"] = "|".join(sorted(set(reasons)))
                rows.append(row)
    stats = []
    for contrast in (a + "-" + b for a, b in CONTRASTS):
        for a, b in WINDOWS:
            subset = [r for r in rows if r["contrast"] == contrast and (r["start_s"], r["end_s"]) == (a, b)]
            valid = [r for r in subset if r["status"] == "VALID_PAIRED_OBSERVATION"]
            entry = {"contrast": contrast, "start_s": a, "end_s": b,
                     "n_expected": len(subset), "n_valid": len(valid), "n_missing_or_failed": len(subset)-len(valid),
                     "available_pair_mean_km": float(np.mean([r["range_difference_km"] for r in valid])) if valid else None,
                     "complete_case_coverage": len(valid) == len(subset) and bool(subset),
                     "scenario_bootstrap_ci95_km": None}
            # One scenario, not seven seeds, is the independent resampling unit.
            if entry["complete_case_coverage"] and len({r["scenario_id"] for r in valid}) > 1:
                by_scenario = {}
                for r in valid:
                    by_scenario.setdefault(r["scenario_id"], []).append(r["range_difference_km"])
                scene_means = np.asarray([np.mean(by_scenario[s]) for s in sorted(by_scenario)])
                rng = np.random.default_rng(20261203)
                samples = scene_means[rng.integers(0, len(scene_means), (10000, len(scene_means)))].mean(axis=1)
                entry["scenario_bootstrap_ci95_km"] = [float(x) for x in np.quantile(samples, [.025, .975])]
            stats.append(entry)
    return rows, stats


def aggregate(plan_path: Path, run_root: Path) -> tuple[dict, dict]:
    plan = read_json(plan_path)
    if plan.get("schema") != "conference-2091-full-flight/1" or plan.get("analysis_windows_s") != [list(v) for v in WINDOWS]:
        raise ValueError("UNEXPECTED_PLAN_PROTOCOL")
    if plan.get("kind") not in ("pilot", "full") or len(plan.get("cases", [])) != (5 if plan["kind"] == "pilot" else 357):
        raise ValueError("UNEXPECTED_CASE_PLAN_SIZE")
    case_ids = [case["case_id"] for case in plan["cases"]]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("DUPLICATE_CASE_ID")
    ids = read_json(ROOT / "data/geometry_f8d2000b/manifest.json")["geometry_ids"]
    if (len(ids) != 2091 or START not in ids or
            sha(ROOT / "data/geometry_f8d2000b/manifest.json") !=
            "e528f7ac6878a7c76b2dfd10b0b8597a499342d209009eaded7e9b967370e9aa"):
        raise ValueError("GEOMETRY_MANIFEST_IDENTITY")
    mission = yaml.safe_load((ROOT / "configs/mission.yaml").read_text(encoding="utf-8"))
    atm = yaml.safe_load((ROOT / "configs/environment.yaml").read_text(encoding="utf-8"))["atmosphere"]
    records, tables = [], {}
    for spec in plan["cases"]:
        record, table = load_case(spec, plan["kind"], run_root, ids, mission, atm)
        records.append(record)
        tables[spec["case_id"]] = table
    hashes = {r.get("reference_identity_hash") for r in records if r["identity_status"] == "RECORDED"}
    revisions = {r.get("source_commit") for r in records if r["identity_status"] == "RECORDED"}
    matched_available = (len(hashes) == 1 and len(revisions) == 1 and
                         all(isinstance(s, str) and re.fullmatch(r"[0-9a-f]{40}", s) for s in revisions))
    common = matched_available and all(r["identity_status"] == "RECORDED" for r in records)
    for r in records:
        r["identity_status"] = ("VERIFIED" if matched_available and r["identity_status"] == "RECORDED"
                                else "MISSING_OR_MISMATCHED")
    pairs, contrasts = _pairs(plan, records)
    groups = []
    for group in "ABCDE":
        subset = [r for r in records if r["group"] == group]
        status = {name: sum(r["record_status"] == name for r in subset) for name in
                  ("COMPLETED", "TERMINAL_FAILURE", "ENGINEERING_ERROR", "INVALID_OR_UNREADABLE", "RUNNING_OR_INTERRUPTED", "NOT_EXECUTED")}
        failures = {}
        for r in subset:
            if r["record_status"] != "COMPLETED":
                category = r["completion_category"] if r["record_status"] != "INVALID_OR_UNREADABLE" else "INVALID_OR_UNREADABLE"
                failures[category] = failures.get(category, 0) + 1
        groups.append({"group": group, "expected": len(subset), "statuses": status,
                       "failure_categories": failures,
                       "wall_s_recorded_total": sum(r["wall_s"] or 0 for r in subset),
                       "wall_s_note": "Sum of case wall times; parallel batch elapsed time is separate."})
    report = {"schema": "conference-cloud-evidence/1", "plan_kind": plan["kind"],
              "plan_sha256": sha(plan_path), "expected_cases": len(plan["cases"]),
              "recorded_cases": sum(r["record_status"] != "NOT_EXECUTED" for r in records),
              "all_case_identity_verified": common,
              "mission_duration_s": 1200, "phase_windows_s": [list(v) for v in WINDOWS],
              "group_summary": groups, "cases": records, "pairs": pairs, "contrast_summary": contrasts,
              "interpretation": "0-300 s is a prefix observation of the 1200 s mission, not a standalone task; failed/missing cases remain in denominators. D/E are historical V16 policy transfer."}
    return report, tables


def _csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("x", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def _plots(report: dict, tables: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"A": "#4E627A", "B": "#175EA8", "C": "#0B8A83", "D": "#B65C35", "E": "#82649A"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .75, "pdf.fonttype": 42})
    nominal = [r for r in report["cases"] if r["scenario_id"] == "h3_00" and
               (r["training_seed"] in (None, 17))]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    trace_rows = []
    for r in nominal:
        source = tables[r["case_id"]]["states"]
        if not source:
            continue
        g = r["group"]
        for ax, field, label in zip(axes, ("height_km", "speed_mps", "range_km"),
                                    ("Altitude / km", "Speed / m s$^{-1}$", "Range / km")):
            ax.plot([v["time_s"] for v in source], [v[field] for v in source], label=g,
                    color=colors[g], linewidth=1.35)
            ax.set_ylabel(label)
        trace_rows.extend({"case_id": r["case_id"], "group": g, **v} for v in source)
    for ax in axes:
        ax.grid(alpha=.18, linewidth=.5)
    if trace_rows:
        axes[0].legend(ncol=5, frameon=False, loc="best")
    axes[-1].set_xlabel("Time / s")
    fig.savefig(out / "nominal_trajectories.png", dpi=220)
    fig.savefig(out / "nominal_trajectories.pdf")
    plt.close(fig)
    _csv(out / "nominal_trajectories.csv", trace_rows,
         ["case_id", "group", "time_s", "height_km", "speed_mps", "gamma_deg", "range_km", "specific_energy_MJ_kg"])

    summary = report["contrast_summary"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=False, layout="constrained")
    for ax, (a, b) in zip(axes, WINDOWS):
        values = [v for v in summary if (v["start_s"], v["end_s"]) == (a, b)]
        for k, item in enumerate(values):
            if item["available_pair_mean_km"] is not None:
                ax.bar(k, item["available_pair_mean_km"], color="#0B8A83" if item["complete_case_coverage"] else "#A8B4BF")
            else:
                ax.text(k, 0, "NA", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(4), [v["contrast"] for v in values], rotation=35)
        ax.set_title(f"{a}–{b} s")
        ax.axhline(0, color="#4E627A", linewidth=.7)
        ax.grid(axis="y", alpha=.18, linewidth=.5)
    axes[0].set_ylabel("Paired range difference / km")
    fig.savefig(out / "phase_contrasts.png", dpi=220)
    fig.savefig(out / "phase_contrasts.pdf")
    plt.close(fig)
    _csv(out / "phase_contrasts.csv", summary,
         ["contrast", "start_s", "end_s", "n_expected", "n_valid", "n_missing_or_failed",
          "available_pair_mean_km", "complete_case_coverage", "scenario_bootstrap_ci95_km"])

    fig, ax = plt.subplots(figsize=(7.8, 3.5), layout="constrained")
    labels = ["COMPLETED", "TERMINAL_FAILURE", "ENGINEERING_ERROR", "INVALID_OR_UNREADABLE", "RUNNING_OR_INTERRUPTED", "NOT_EXECUTED"]
    palette = ["#0B8A83", "#B65C35", "#9A384A", "#6C365E", "#A8B4BF", "#D5DDE2"]
    bottom = np.zeros(5)
    for key, color in zip(labels, palette):
        values = np.asarray([g["statuses"][key] for g in report["group_summary"]])
        ax.bar(range(5), values, bottom=bottom, color=color, label=key, width=.65)
        bottom += values
    ax.set_xticks(range(5), list("ABCDE")); ax.set_ylabel("Expected flight count")
    ax.legend(ncol=3, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, 1.22))
    ax.grid(axis="y", alpha=.18, linewidth=.5)
    fig.savefig(out / "case_outcomes.png", dpi=220)
    fig.savefig(out / "case_outcomes.pdf")
    plt.close(fig)
    _csv(out / "case_outcomes.csv", report["group_summary"],
         ["group", "expected", "statuses", "failure_categories", "wall_s_recorded_total", "wall_s_note"])


def write_report(report: dict, tables: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=False)
    (out / "CLOUD_EVIDENCE.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _csv(out / "cases.csv", report["cases"],
         ["case_id", "group", "scenario_id", "training_seed", "record_status", "completion_category",
          "stop", "t_end_s", "range_km", "wall_s", "fixed_identity_status", "identity_status",
          "geometry_changes_recorded", "error_type", "error_message", "windows", "raw_files"])
    phase_rows = []
    for case in report["cases"]:
        for p in case["windows"]:
            phase_rows.append({"case_id": case["case_id"], "group": case["group"],
                               "scenario_id": case["scenario_id"], "training_seed": case["training_seed"],
                               **p})
    _csv(out / "phases.csv", phase_rows,
         ["case_id", "group", "scenario_id", "training_seed", "start_s", "end_s", "window_status",
          "range_increment_km", "specific_energy_start_J_kg", "specific_energy_end_J_kg",
          "sampled_heat_load_MJ_m2", "CL_sample_mean", "CD_sample_mean", "LD_sample_mean",
          "Mach_sample_mean", "sampled_constraint_margins", "transition_start_count",
          "true_ocp_channel_count", "action_substitution_count", "start", "end"])
    _csv(out / "pairs.csv", report["pairs"],
         ["contrast", "scenario_id", "training_seed", "start_s", "end_s", "left_case_id", "right_case_id",
          "left_range_km", "right_range_km", "range_difference_km", "status"])
    _plots(report, tables, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report, tables = aggregate(args.plan, args.runs)
    write_report(report, tables, args.out)
    print(json.dumps({"out": str(args.out), "cases": report["expected_cases"],
                      "recorded": report["recorded_cases"],
                      "identity_verified": report["all_case_identity_verified"]}, sort_keys=True))


if __name__ == "__main__":
    main()
