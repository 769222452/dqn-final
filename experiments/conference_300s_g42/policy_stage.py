"""Fresh historical PI training and immutable, independent generalisation flights.

The historical learning algorithm is called unchanged, one checkpointed iteration
at a time. Runtime injection and additional logging are confined to spawned worker
processes. No archived V16 policy weights are loaded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np
from certified_flight import CL_ACTIONS, OracleRequired, build_flight
from certified_flight.serialization import clean
from rollout_improvement import rollouts as R
from rollout_improvement import training as T
from rollout_improvement.features import FEATURE_NAMES, STATE_INPUTS
from rollout_improvement.policy import ChainPolicy, DECISION_S, constant_stage
from experiments.conference_300s_g42.common import START, START_DISPLAY

SEEDS = (17, 23, 41, 59, 83, 97, 101)
MODES = ("fixed", "morph")
_ACTIVE = None
MISSION_S = 300.


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(T._jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def object_sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bind(path, value):
    """Create an identity once, refusing silent reuse after any identity change."""
    path = Path(path)
    if path.exists():
        if canonical(load(path)) != canonical(value):
            raise ValueError("Identity mismatch: " + str(path))
    else:
        T.save_json(path, value)


def preserve_partial_iteration(run, iteration):
    path = Path(run) / ("iter_%03d" % iteration)
    if path.exists():
        destination = Path(run) / "attempts" / (path.name + "_" + uuid.uuid4().hex)
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)
        return destination
    return None


def logged_fly(certifier, policy, until=None):
    """Original certified_fly decisions, with append-only state/control evidence."""
    env = certifier.env
    G, stop, acts = 0., None, []
    path = Path(certifier.folder).parent / "steps.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        while until is None or env.t < until - 1e-9:
            pref = policy.preference()
            pool = certifier.pool(pref)
            if not pool["mask"].any():
                stop = "NEXT_STATE_NOT_CERTIFIED"
                break
            action = int(np.argmax(np.where(pool["mask"], pref, -np.inf)))
            try:
                reward, done, info = certifier.commit(pool, action)
            except OracleRequired as exc:
                stop = "EXECUTION_REFUSED:" + exc.reason
                break
            from experiments.conference_300s_g42.common import EXCLUDED
            if info['source_geometry'] in EXCLUDED or info['target_geometry'] in EXCLUDED:
                raise RuntimeError('Excluded geometry entered the actual flight')
            G += float(reward)
            acts.append(action)
            row = {"t_end_s": float(env.t), "state_end": np.asarray(env.x).tolist(),
                   "action": action, "requested_action": int(np.argmax(pref)),
                   "reward": float(reward), "outcome": env.last_outcome, "info": info}
            # Same non-finite evidence convention as certified_flight's own
            # proof writer (non-finite diagnostics become explicit JSON null).
            stream.write(canonical(clean(row)) + "\n")
            stream.flush()
            if done:
                stop = "DONE"
                break
    return G, stop, acts


def _dispatch_worker(payload):
    """Only runtime construction/logging differ from the original branch worker."""
    job, config, identity = payload
    kind, args = job
    folder = Path(args[0])
    folder.mkdir(parents=True, exist_ok=True)
    task_identity = {"experiment": identity, "kind": kind,
                     "arguments_sha256": object_sha(args[1:]), "runtime": config}
    bind(folder / "identity.json", task_identity)
    original_build, original_fly = R.build_flight, R.certified_fly
    R.build_flight = lambda path, label, initial_offset=None: build_flight(
        path, label, initial_offset=initial_offset, config=config)
    R.certified_fly = logged_fly
    try:
        result = R.dispatch(job)
        T.save_json(folder / "job_result.json", result)
        if "error" in result:
            T.save_json(folder / "error.json", {"kind": "ENGINEERING_ERROR", "traceback": result["error"]})
        return result
    finally:
        R.build_flight, R.certified_fly = original_build, original_fly


def configured_jobs(jobs, workers, costs=None):
    if _ACTIVE is None:
        raise RuntimeError("Training runtime was not bound")
    config, identity = _ACTIVE
    order = sorted(range(len(jobs)), key=lambda k: -costs[k]) if costs is not None else list(range(len(jobs)))
    results = [None] * len(jobs)
    if not jobs:
        return results
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for k, result in zip(order, pool.imap(_dispatch_worker,
                [(jobs[k], config, identity) for k in order], chunksize=1)):
            results[k] = result
            if "error" in result:
                raise RuntimeError("Training worker failed; evidence preserved at " + jobs[k][1][0] + "\n" + result["error"])
    return results


def settings(protocol):
    if protocol['mission_s'] != MISSION_S or protocol['mission_config'] != 'configs/mission_300s.yaml':
        raise ValueError('Independent 300 s mission identity required')
    cfg = dict(protocol["training"])
    required = {"iterations": 300, "states": 25, "stride": 48., "window": 48., "candidates": 14,
                "initial_cl": .025, "continuation": "open-loop", "min_advantage": 1e-5,
                "patience": 4, "hidden": [16, 16], "members": 5, "overrides": False,
                "blocks": [], "keep_evidence": True, "use_stop_rule": True,
                "label_keep": 7, "label_decay": .5,
                "early_stop_no_accept": 12, "clean_sweep_stop": False}
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError("Frozen historical training setting differs: " + key)
    if tuple(protocol["seeds"]) != SEEDS or tuple(protocol["modes"]) != MODES:
        raise ValueError("Seed/mode protocol differs")
    return cfg


def no_accept_stop(history, patience=None):
    """User-amended stopping rule; scan radius still uses the original patience=4."""
    if len(history) >= 12 and not any(r['accepted'] for r in history[-12:]):
        return 'no candidate accepted in 12 iterations'
    return None


def training_identity(identity, seed, mode, spec):
    return {"schema": "conference-retrain-policy/1", "experiment": identity,
            "seed": seed, "mode": mode, "training": spec,
            "training_initial_state": "nominal", "candidate_acceptance": "historical_exact_nominal_return"}


def common_context(protocol_path, scenarios_path, model, mode):
    from experiments.conference_300s_g42 import common
    qualification = load(Path(model).parent / "qualification" / "AB_metrics.json")
    if qualification.get("status") != "COMPLETE" or not all(qualification.get(k) is True for k in (
            "qualification_passed", "P1_physical_gate_passed", "accuracy_gate_passed")) or \
            qualification.get("model_sha256") != sha(model):
        raise ValueError("Fresh surrogate has not passed every frozen qualification gate")
    cfg = common.runtime(model, fixed=mode == "fixed", primary="surrogate")
    ident = common.identity(protocol_path, scenarios_path, model, cfg)
    return cfg, ident


def train_one(protocol_path, scenarios_path, model, out, seed, mode, workers):
    global _ACTIVE
    protocol = load(protocol_path)
    spec = settings(protocol)
    if seed not in SEEDS or mode not in MODES:
        raise ValueError("Undeclared seed or mode")
    cfg, identity = common_context(protocol_path, scenarios_path, model, mode)
    require_smoke(out, identity, mode)
    run = Path(out) / "train" / (mode + "_s%d" % seed)
    run.mkdir(parents=True, exist_ok=True)
    bound = training_identity(identity, seed, mode, spec)
    bind(run / "identity.json", bound)
    complete = run / "TRAIN_COMPLETE.json"
    state_path = run / "state.json"
    if complete.exists():
        receipt = load(complete)
        if receipt["identity_sha256"] != object_sha(bound) or receipt["state_sha256"] != sha(state_path):
            raise ValueError("Completed training receipt differs")
        return receipt
    state = load(state_path) if state_path.exists() else {"iteration": 0}
    if state.get("seed", seed) != seed or state["iteration"] > spec["iterations"]:
        raise ValueError("Invalid training checkpoint")
    if state_path.exists():
        checkpoint = load(run / "checkpoints" / ("state_%06d.json" % state["iteration"]))
        if checkpoint != {"identity_sha256": object_sha(bound), "state": state}:
            raise ValueError("Training checkpoint identity/content differs")
    started = time.perf_counter()
    previous, original_save, original_stop = T.run_jobs, T.save_json, T.stop_reason
    def checkpointed_save(path, value):
        # The immutable copy is committed first. Interruption before the mutable
        # state write leaves the previous valid checkpoint available for resume.
        if Path(path).resolve() == state_path.resolve():
            checkpoint_path = run / "checkpoints" / ("state_%06d.json" % value["iteration"])
            content = {"identity_sha256": object_sha(bound), "state": T._jsonable(value)}
            if checkpoint_path.exists() and load(checkpoint_path) != content:
                prior = run / "attempts" / (checkpoint_path.name + "_" + uuid.uuid4().hex)
                prior.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_path.rename(prior)
            original_save(checkpoint_path, content)
        original_save(path, value)
    _ACTIVE, T.run_jobs = (cfg, identity), configured_jobs
    T.save_json = checkpointed_save
    T.stop_reason = no_accept_stop
    try:
        while state["iteration"] < spec["iterations"] and not state.get("converged"):
            preserve_partial_iteration(run, state["iteration"])
            state = T.train(run, seed=seed, iterations=1, workers=workers,
                            mission_s=MISSION_S,
                            states=spec["states"], stride=spec["stride"], window=spec["window"],
                            candidates=spec["candidates"], initial_cl=spec["initial_cl"],
                            min_advantage=spec["min_advantage"], continuation=spec["continuation"],
                            inputs=STATE_INPUTS, overrides=False, use_stop_rule=True, keep_evidence=True,
                            patience=spec["patience"], label_keep=spec["label_keep"],
                            label_decay=spec["label_decay"], hidden=tuple(spec["hidden"]), blocks=(),
                            log=lambda message: print(message, flush=True))
            bind(run / "identity.json", bound)
        receipt = {"status": "COMPLETE", "seed": seed, "mode": mode, "iteration": state["iteration"],
                   "accepted_iterations": sum(x["accepted"] for x in state["history"]),
                   "reason": state.get("converged", {}).get("reason", "iteration_cap"),
                   "state_sha256": sha(state_path), "identity_sha256": object_sha(bound),
                   "invocation_wall_s": time.perf_counter() - started}
        T.save_json(complete, receipt)
        return receipt
    except BaseException:
        T.save_json(run / ("error_" + uuid.uuid4().hex + ".json"),
                    {"traceback": traceback.format_exc(), "iteration": state["iteration"],
                     "elapsed_s": time.perf_counter() - started})
        raise
    finally:
        T.run_jobs, T.save_json, T.stop_reason, _ACTIVE = previous, original_save, original_stop, None


FEATURE_DEFINITION = {"all_features": list(FEATURE_NAMES), "inputs": STATE_INPUTS,
    "normalization": ["(h-40000)/10000", "(V-2400)/800", "gamma/0.1", "alpha/0.1", "t/1200", "(prev_CL-0.04)/0.04"],
    "action_CL": list(CL_ACTIONS), "decision_seconds": DECISION_S,
    "ensemble_members": 5, "hidden": [16, 16], "selection": "historical_neighbourhood_LCB_mean_minus_std"}


def freeze(protocol_path, scenarios_path, model, out):
    protocol = load(protocol_path)
    settings(protocol)
    out = Path(out)
    manifest = {"schema": "conference-retrained-frozen-policies/1", "protocol_sha256": sha(protocol_path),
                "scenarios_sha256": sha(scenarios_path), "model_sha256": sha(model), "policies": []}
    for mode in MODES:
        cfg, identity = common_context(protocol_path, scenarios_path, model, mode)
        for seed in SEEDS:
            run = out / "train" / (mode + "_s%d" % seed)
            state_file, receipt_file = run / "state.json", run / "TRAIN_COMPLETE.json"
            receipt = load(receipt_file)
            state, bound = load(state_file), load(run / "identity.json")
            if receipt["state_sha256"] != sha(state_file) or receipt["identity_sha256"] != object_sha(bound):
                raise ValueError("Training receipt mismatch: " + str(run))
            if bound["experiment"] != identity or bound["seed"] != seed or bound["mode"] != mode:
                raise ValueError("Frozen runtime differs from training")
            if not state.get("converged") and state["iteration"] != protocol["training"]["iterations"]:
                raise ValueError("Attempt to freeze unfinished training")
            bundle = {"schema": "conference-retrained-policy/1", "seed": seed, "mode": mode,
                      "chain": state["chain"], "experiment": identity, "features": FEATURE_DEFINITION,
                      "training_state_sha256": sha(state_file), "iteration": state["iteration"],
                      "accepted_iterations": receipt["accepted_iterations"], "stop_reason": receipt["reason"]}
            path = out / "frozen" / (mode + "_s%d.json" % seed)
            bind(path, bundle)
            manifest["policies"].append({"mode": mode, "seed": seed,
                "path": str(path.relative_to(out)), "sha256": sha(path)})
    bind(out / "FROZEN.json", manifest)
    return manifest


def validate_scenarios(path):
    data = load(path)
    rows = [data["nominal"]] + data["test"]
    if len(data["test"]) != 40 or len({x["scenario_id"] for x in rows}) != 41:
        raise ValueError("Expected nominal plus 40 unique held-out scenarios")
    offsets = [(float(x["offset_h_m"]), float(x["offset_V_mps"])) for x in rows]
    if offsets[0] != (0., 0.) or len(set(offsets)) != 41:
        raise ValueError("Nominal/test overlap or duplicate test state")
    return rows


def outcome_category(stop, terminal):
    if stop == "DONE" and terminal == "SUCCESS":
        return "COMPLETE"
    if stop == "NEXT_STATE_NOT_CERTIFIED":
        return "CERTIFICATION_REFUSED"
    if stop and stop.startswith("EXECUTION_REFUSED:"):
        return "EXECUTION_REFUSED"
    if terminal in ("CONSTRAINT_VIOLATION", "AERO_DOMAIN_EXIT", "NUMERICAL_FAILURE"):
        return terminal
    return "INCOMPLETE"


def _evaluate_worker(job):
    folder, config, ident, chain, scenario, method, seed, mode = job
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bind(folder / "identity.json", ident)
    receipt = folder / "COMPLETE.json"
    summary_file = folder / "summary.json"
    if receipt.exists():
        done = load(receipt)
        if done["identity_sha256"] != object_sha(ident) or done["summary_sha256"] != sha(summary_file) or \
                done["steps_sha256"] != sha(folder / "run" / "steps.jsonl"):
            raise ValueError("Evaluation cache identity/hash mismatch")
        return load(summary_file)
    if (folder / "error.json").exists():
        raise RuntimeError("Prior evaluation engineering failure requires review: " + str(folder))
    if (folder / "run").exists():
        prior = folder / "attempts" / ("partial_" + uuid.uuid4().hex)
        prior.parent.mkdir(parents=True, exist_ok=True)
        (folder / "run").rename(prior)
    started = time.perf_counter()
    try:
        env, certifier = build_flight(folder / "run", "frozen_generalization",
                initial_offset=(scenario["offset_h_m"], scenario["offset_V_mps"]), config=config)
        policy = ChainPolicy(chain, env)
        G, stop, acts = logged_fly(certifier, policy)
        fixed_ok = True
        changes, channels, physical_violations = 0, Counter(), 0
        for line in (folder / "run" / "steps.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line); info = row["info"]
            channels[info["channel"]] += 1
            changes += bool(info["transition_started"])
            margins = info.get("execution_audit_margins", {})
            physical_violations += int(any(value is not None and value < -1e-7 for value in margins.values()))
            physical_violations += int(info.get("outcome") == "CONSTRAINT_VIOLATION")
            if mode == "fixed":
                fixed_ok &= (info["source_geometry"] == START and info["target_geometry"] == START
                             and not info["transition_started"])
        if not fixed_ok:
            raise RuntimeError("Fixed geometry identity violated")
        result = {"method": method, "mode": mode, "seed": seed, "scenario": scenario,
                  "initial_geometry": START, "initial_geometry_display": START_DISPLAY,
                  "G": G, "range_km": float(env.x[3] / 1000.), "t_end_s": float(env.t),
                  "terminal_state": np.asarray(env.x).tolist(), "stop": stop,
                  "terminal_outcome": env.last_outcome, "category": outcome_category(stop, env.last_outcome),
                  "completed": stop == "DONE" and env.last_outcome == "SUCCESS" and abs(env.t - MISSION_S) < 1e-6,
                  "steps": len(acts), "schedule": policy.decisions, "geometry_changes": changes,
                  "fixed_geometry_verified": fixed_ok, "channels": dict(channels),
                  "physical_violation_records": physical_violations,
                  "wall_s": time.perf_counter() - started}
        T.save_json(summary_file, result)
        T.save_json(receipt, {"identity_sha256": object_sha(ident), "summary_sha256": sha(summary_file),
                             "steps_sha256": sha(folder / "run" / "steps.jsonl")})
        return result
    except BaseException:
        T.save_json(folder / "error.json", {"traceback": traceback.format_exc(),
                                            "wall_s": time.perf_counter() - started})
        raise


def require_smoke(out, identity, mode):
    manifest = load(Path(out) / "SMOKE.json")
    item = manifest["modes"][mode]
    folder = Path(out) / "smoke" / mode
    if item["experiment_identity_sha256"] != object_sha(identity) or \
            item["receipt_sha256"] != sha(folder / "COMPLETE.json"):
        raise ValueError("Smoke identity/receipt differs")
    done, result = load(folder / "COMPLETE.json"), load(folder / "summary.json")
    if done["summary_sha256"] != sha(folder / "summary.json") or \
            done["steps_sha256"] != sha(folder / "run" / "steps.jsonl") or \
            not result["completed"] or result["physical_violation_records"] != 0:
        raise ValueError("Full certified smoke has not passed")


def smoke(protocol_path, scenarios_path, model, out, workers):
    """Fresh proxy's nominal 300 s qualification in both geometry modes."""
    settings(load(protocol_path))
    nominal = validate_scenarios(scenarios_path)[0]
    jobs, identities = [], {}
    for mode in MODES:
        cfg, identity = common_context(protocol_path, scenarios_path, model, mode)
        identities[mode] = identity
        ident = {"experiment": identity, "method": "pretraining_nominal_smoke", "mode": mode,
                 "scenario": nominal, "chain": [constant_stage(.025)]}
        jobs.append((str(Path(out) / "smoke" / mode), cfg, ident, [constant_stage(.025)],
                     nominal, "smoke", None, mode))
    with mp.get_context("spawn").Pool(min(workers, 2)) as pool:
        results = pool.map(_evaluate_worker, jobs, chunksize=1)
    if not all(x["completed"] and x["physical_violation_records"] == 0 for x in results):
        T.save_json(Path(out) / "SMOKE_FAILED.json", {"results": results})
        raise RuntimeError("Nominal full-flight smoke failed; results preserved, no RL training permitted")
    manifest = {"status": "COMPLETE", "mission_s": MISSION_S, "modes": {}}
    for result in results:
        mode = result["mode"]
        manifest["modes"][mode] = {"experiment_identity_sha256": object_sha(identities[mode]),
            "receipt_sha256": sha(Path(out) / "smoke" / mode / "COMPLETE.json"),
            "completed": result["completed"], "physical_violation_records": result["physical_violation_records"]}
    bind(Path(out) / "SMOKE.json", manifest)
    return manifest


def evaluation_jobs(protocol_path, scenarios_path, model, out):
    out = Path(out)
    frozen = load(out / "FROZEN.json")
    if (frozen["protocol_sha256"], frozen["scenarios_sha256"], frozen["model_sha256"]) != (
            sha(protocol_path), sha(scenarios_path), sha(model)):
        raise ValueError("Frozen evaluation identity mismatch")
    if {(x["mode"], x["seed"]) for x in frozen["policies"]} != {(m, s) for m in MODES for s in SEEDS}:
        raise ValueError("Incomplete frozen policy matrix")
    scenarios = validate_scenarios(scenarios_path)
    jobs = []
    for mode in MODES:
        config, identity = common_context(protocol_path, scenarios_path, model, mode)
        policies = [("constant", None, [constant_stage(.025)], object_sha([constant_stage(.025)]))]
        for item in frozen["policies"]:
            if item["mode"] != mode:
                continue
            path = out / item["path"]
            if sha(path) != item["sha256"]:
                raise ValueError("Frozen weights changed: " + str(path))
            bundle = load(path)
            if bundle["experiment"] != identity or bundle["features"] != FEATURE_DEFINITION:
                raise ValueError("Frozen model identity/features differ")
            policies.append(("learned", item["seed"], bundle["chain"], item["sha256"]))
        for method, seed, chain, policy_hash in policies:
            label = mode + ("_constant" if seed is None else "_s%d" % seed)
            for scenario in scenarios:
                ident = {"experiment": identity, "frozen_manifest_sha256": sha(out / "FROZEN.json"),
                         "policy_sha256": policy_hash, "scenario": scenario, "method": method,
                         "mode": mode, "seed": seed}
                folder = out / "evaluation" / label / scenario["scenario_id"]
                jobs.append((str(folder), config, ident, chain, scenario, method, seed, mode))
    return jobs


def evaluate(protocol_path, scenarios_path, model, out, workers):
    jobs = evaluation_jobs(protocol_path, scenarios_path, model, out)
    before = sha(Path(out) / "FROZEN.json")
    results = []
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for result in pool.imap_unordered(_evaluate_worker, jobs, chunksize=1):
            results.append(result)
            print("frozen evaluation %d/%d" % (len(results), len(jobs)), flush=True)
    if sha(Path(out) / "FROZEN.json") != before:
        raise ValueError("Frozen manifest changed during evaluation")
    for item in load(Path(out) / "FROZEN.json")["policies"]:
        if sha(Path(out) / item["path"]) != item["sha256"]:
            raise ValueError("Frozen weights changed during evaluation")
    summary = {"schema": "conference-retrained-generalization/1", "expected": len(jobs),
               "recorded": len(results), "completed": sum(x["completed"] for x in results),
               "cases": sorted(results, key=lambda x: (x["mode"], x["seed"] or 0, x["scenario"]["scenario_id"])),
               "test_scope": "40 previously unused initial h/V offsets; nominal reported separately",
               "selection_used_test_results": False, "frozen_manifest_sha256": before}
    T.save_json(Path(out) / "GENERALIZATION.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("smoke", "train", "freeze", "evaluate", "all"))
    for name in ("protocol", "scenarios", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 48:
        parser.error("workers must be 1..48")
    if args.command in ("smoke", "all"):
        smoke(args.protocol, args.scenarios, args.model, args.out, args.workers)
    if args.command in ("train", "all"):
        for mode in ([args.mode] if args.mode else MODES):
            for seed in ([args.seed] if args.seed else SEEDS):
                train_one(args.protocol, args.scenarios, args.model, args.out, seed, mode, args.workers)
    if args.command in ("freeze", "all"):
        freeze(args.protocol, args.scenarios, args.model, args.out)
    if args.command in ("evaluate", "all"):
        evaluate(args.protocol, args.scenarios, args.model, args.out, args.workers)


if __name__ == "__main__":
    main()
