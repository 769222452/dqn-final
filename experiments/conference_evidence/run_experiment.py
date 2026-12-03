"""Run identified 2091-geometry flights on the historical 1200 s mission.

Pilot uses the same full 1200 s scientific flight as formal runs. The separate
preflight mode is an engineering check and is never included in comparisons.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from certified_flight.build import build_flight, runtime_config  # noqa: E402
from certified_flight.certification import PASS  # noqa: E402
from certified_flight.objectives import objective_runtime_config  # noqa: E402
from certified_flight.serialization import clean, write_json  # noqa: E402
from certified_flight.surrogate import OracleRequired  # noqa: E402
from rollout_improvement.evaluation import test_set_points  # noqa: E402
from rollout_improvement.policy import ChainPolicy, constant_stage  # noqa: E402

from prepare_runtime import FILES, digest, verify_assets  # noqa: E402

BASE_COMMIT = "1a3ace45946f0a0b25e680cc051ba9382d30c669"
START = "F8D_01351"
SEEDS = (17, 23, 41, 59, 83, 97, 101)
GROUPS = {
    "A": {"fixed": True, "primary": "physics_baseline", "policy": "constant_0.025"},
    "B": {"fixed": True, "primary": "surrogate", "policy": "constant_0.025"},
    "C": {"fixed": False, "primary": "surrogate", "policy": "constant_0.025"},
    "D": {"fixed": False, "primary": "surrogate", "policy": "historical_v16_policy_transfer"},
    "E": {"fixed": True, "primary": "surrogate", "policy": "historical_v16_policy_transfer"},
}
POLICY_DIR = ROOT / "experiments/aoa_fix/policies"


def source_revision() -> str | None:
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if p.returncode == 0:
        return p.stdout.strip()
    revision = os.environ.get("CONFERENCE_SOURCE_COMMIT")
    if revision is not None and len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
        return revision
    raise RuntimeError("Source commit unavailable; archive runs require CONFERENCE_SOURCE_COMMIT")


def make_plan(kind: str) -> dict:
    if kind not in ("pilot", "full"):
        raise ValueError(kind)
    offsets, _ = test_set_points("held-out-3")
    offsets = offsets[:1] if kind == "pilot" else offsets[:21]
    cases = []
    for scenario, (dh, dv) in enumerate(offsets):
        for group in GROUPS:
            seeds = SEEDS if group in ("D", "E") and kind == "full" else ((17,) if group in ("D", "E") else (None,))
            for seed in seeds:
                case_id = f"{group}_s{scenario:02d}" + (f"_seed{seed}" if seed is not None else "")
                cases.append({"case_id": case_id, "group": group, "scenario_id": f"h3_{scenario:02d}",
                              "offset_h_m": dh, "offset_V_mps": dv, "training_seed": seed,
                              **GROUPS[group]})
    return {"schema": "conference-2091-full-flight/1", "kind": kind, "historical_base": BASE_COMMIT,
            "analysis_windows_s": [[0, 90], [90, 300], [0, 300], [0, 1200]],
            "task_duration_s": 1200, "start_geometry": START, "geometry_count": 2091,
            "candidate_rule": "all_2091_for_morphing; only_start_geometry_for_fixed",
            "controller": "aligned@minimal_first; 30 s guard; independent 0.1 s audit; true OCP standby",
            "policy_transfer_caveat": "D/E use reloadable historical V16 seed weights, not omitted aligned retraining weights",
            "qualification_caveat": "2091 controller qualification originally used 96 selectable shapes; all-2091 pilot is required",
            "cases": cases}


def save_plan(out: Path, kind: str) -> None:
    plan = make_plan(kind)
    if out.exists():
        if json.loads(out.read_text(encoding="utf-8")) != plan:
            raise ValueError("Existing plan differs; refusing to overwrite")
    else:
        write_json(out, plan)
    print(json.dumps({"plan": str(out), "kind": kind, "cases": len(plan["cases"])}, sort_keys=True))


def runtime(case: dict) -> dict:
    verify_assets()
    cfg = objective_runtime_config(runtime_config(), "aligned",
                                   surrogate="data/surrogate_v4c/controller.npz", safety_variant="minimal_first")
    physical = cfg["physical"]
    physical["snapshot"] = "data/geometry_f8d2000b"
    physical["start_geometry"] = START
    physical["primary_controller"] = case["primary"]
    if case["fixed"]:
        physical["allowed_geometry_ids"] = [START]
    if cfg["safety_options"]["lookahead_horizon_s"] != 30.0 or not cfg["safety_options"]["lookahead_enabled"]:
        raise ValueError("Historical lookahead settings changed")
    if physical["transition"]["duration_s"] != 8.0:
        raise ValueError("Historical transition duration changed")
    return cfg


def policy(case: dict, env) -> ChainPolicy:
    if case["training_seed"] is None:
        chain = [constant_stage(.025)]
    else:
        p = POLICY_DIR / f"final_seed{case['training_seed']}.json"
        chain = json.loads(p.read_text(encoding="utf-8"))["chain"]
    return ChainPolicy(chain, env)


def identity(case: dict, cfg: dict, kind: str) -> dict:
    sources = ["configs/mission.yaml", "configs/trajectory.yaml", "configs/vehicle.yaml",
               "configs/environment.yaml", "configs/teacher_profile.json", "configs/runtime.json"]
    sources.extend(FILES)
    sources.extend(str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(POLICY_DIR.glob("final_seed*.json")))
    sources.extend(str(p.relative_to(ROOT)).replace("\\", "/")
                   for p in sorted((ROOT / "src/certified_flight").glob("*.py")))
    sources.extend(str(p.relative_to(ROOT)).replace("\\", "/")
                   for p in sorted((ROOT / "src/rollout_improvement").glob("*.py")))
    sources.append("experiments/conference_evidence/run_experiment.py")
    return {"source_commit": source_revision(), "kind": kind, "case": case,
            "runtime": cfg, "file_sha256": {p: digest(ROOT / p) for p in sources}}


def run_case(plan_path: Path, case_id: str, out_root: Path, max_decisions: int | None = None) -> None:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    declared = make_plan(plan["kind"])
    if plan != declared:
        raise ValueError("Plan differs from frozen case specification")
    case = next((c for c in plan["cases"] if c["case_id"] == case_id), None)
    if case is None:
        raise ValueError(f"Unknown case: {case_id}")
    if plan["kind"] in ("pilot", "full") and max_decisions is not None:
        raise ValueError("Scientific pilot/full flights must use all 400 decisions")
    decisions = 400 if max_decisions is None else max_decisions
    out = out_root / plan["kind"] / case_id
    if out.exists():
        raise FileExistsError(f"Existing case output; no silent reuse or retry: {out}")
    out.mkdir(parents=True)
    started = time.perf_counter()
    rows = []
    stop = "MAX_DECISIONS"
    env = None
    try:
        cfg = runtime(case)
        write_json(out / "identity.json", identity(case, cfg, plan["kind"]))
        env, certifier = build_flight(out / "run", case_id,
                                      initial_offset=(case["offset_h_m"], case["offset_V_mps"]), config=cfg)
        pi = policy(case, env)
        with (out / "steps.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for k in range(decisions):
                tick = time.perf_counter()
                pref = pi.preference()
                pool = certifier.pool(pref)
                if not pool["mask"].any():
                    stop = "NEXT_STATE_NOT_CERTIFIED"
                    break
                action = int(np.argmax(np.where(pool["mask"], pref, -np.inf)))
                try:
                    _, done, info = certifier.commit(pool, action)
                except OracleRequired as exc:
                    stop = "EXECUTION_REFUSED:" + exc.reason
                    break
                row = {"step": k, "t_start_s": info["t_start_s"], "t_end_s": env.t,
                       "state_end": env.x.tolist(),
                       "action": action, "requested_action": int(np.argmax(pref)),
                       "CL_cmd": info["CL_cmd"], "executed_CL_mean": info["executed_CL_mean"],
                       "range_m": info["range_m"], "pre_context": info["pre_context"],
                       "post_context": info["post_context"], "plant": info["plant"],
                       "quantities_start": info["plant"]["q_start"],
                       "source_geometry": info["source_geometry"], "target_geometry": info["target_geometry"],
                       "transition_started": info["transition_started"],
                       "transition_locked": info["transition_locked"],
                       "transition_start_s": info["transition_start_s"],
                       "fraction_start": info["fraction_start"], "fraction_end": info["fraction_end"],
                       "channel": info["channel"], "generator": info["generator"],
                       "corrector_source": info.get("post_correction", {}).get("selected_source"),
                       "lookahead_status": info.get("lookahead", {}).get("status"),
                       "execution_audit_min_margin": info["execution_audit_min_margin"],
                       "execution_audit_margins": info["execution_audit_margins"],
                       "wall_s": time.perf_counter() - tick}
                stream.write(json.dumps(clean(row), allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
                if k % 10 == 0:
                    print(f"{case_id} t={env.t:.0f} s={env.x[3]/1000:.3f}km "+
                          f"geom={info['target_geometry']} channel={info['channel']}", flush=True)
                if done:
                    stop = env.last_outcome
                    break
        fixed_verified = (not case["fixed"] or all(r["source_geometry"] == START and
                          r["target_geometry"] == START and not r["transition_started"] and
                          r["fraction_start"] == 1.0 and r["fraction_end"] == 1.0 for r in rows))
        channels = {k: sum(r["channel"] == k for r in rows) for k in sorted({r["channel"] for r in rows})}
        summary = {"case_id": case_id, "group": case["group"], "scenario_id": case["scenario_id"],
                   "training_seed": case["training_seed"], "stop": stop, "t_end_s": float(env.t),
                   "terminal_state": env.x.tolist(),
                   "completed": stop == "SUCCESS" and abs(env.t - 1200.0) < 1e-6,
                   "range_km": float(env.x[3] / 1000), "wall_s": time.perf_counter() - started,
                   "steps": len(rows), "channels": channels, "fixed_geometry_verified": fixed_verified,
                   "geometry_changes": sum(r["transition_started"] for r in rows)}
        write_json(out / "summary.json", summary)
        if not fixed_verified:
            raise RuntimeError("Fixed geometry identity violated")
        print(json.dumps(summary, sort_keys=True), flush=True)
    except BaseException as exc:
        write_json(out / "error.json", {"type": type(exc).__name__, "message": str(exc),
                                        "traceback": traceback.format_exc(),
                                        "elapsed_s": time.perf_counter() - started})
        raise


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("plan")
    s.add_argument("--kind", choices=("pilot", "full"), required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("run")
    s.add_argument("--plan", type=Path, required=True)
    s.add_argument("--case", required=True)
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.command == "plan":
        save_plan(a.out, a.kind)
    else:
        run_case(a.plan, a.case, a.out)


if __name__ == "__main__":
    main()
