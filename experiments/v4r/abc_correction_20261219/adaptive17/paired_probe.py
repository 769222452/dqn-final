"""Run selected fit-only flights with the real worker, never a training or map root.

The caller supplies either a paired policy or --teacher, a fit manifest, and indices.
Use separate processes for reference/checked/native, then compare the three reports.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


def remove_timers(value):
    """Strip only actual timer fields, retaining all scientific and identity fields."""
    timers = {"wall_s", "recording_wall_s", "inference_wall_s", "optimization_wall_s", "teacher_s"}
    if isinstance(value, dict):
        return {k: remove_timers(v) for k, v in value.items() if k not in timers}
    if isinstance(value, list):
        return [remove_timers(x) for x in value]
    return value


def _run(args, folder):
    os.environ.update(ADAPTIVE17_ROOT=str(folder/"probe_open"),
                      PAIRED_OPEN_ROOT=str(folder/"probe_open"),
                      PAIRED_CENTER_ROOT=str(folder/"probe_center"))
    from . import fast_aero, flights, curriculum
    from .arm import PAIRED, ARM, MORPH
    from .open_initial import initial_cl
    from target_rl.scenario import Target
    if not PAIRED or not curriculum.OPEN:
        raise ValueError("set ADAPTIVE17_ARM and ADAPTIVE17_OPEN=1")
    points = json.loads(args.manifest.read_bytes())
    if len(set(args.indices)) != len(args.indices) or not all(0 <= k < len(points) for k in args.indices):
        raise ValueError("invalid or duplicate indices")
    for k in args.indices:
        x = points[k]
        if x["split"] != "fit" or x["case"]["split"] != "fit" or x["case"]["scenario"]["level"] != "L2":
            raise ValueError("only L2 fit records are allowed")
    spec = fast_aero.identity()
    curriculum.init_worker(spec)
    policy = None if args.teacher else flights.publish_model(json.loads(args.model.read_bytes()))
    if policy:
        flights.model(policy)
    sim = flights.ca.runtime()
    engine = getattr(sim.db, "_paired_aero", None)
    if (engine is not None) != (MORPH and spec["mode"] != "reference"):
        raise ValueError("worker installation mismatch")
    mode = flights.c.LABEL if args.teacher or args.labels else flights.c.NET
    result = []
    for k in args.indices:
        case = points[k]["case"]
        initial_cl(Target(**case["target"]))
        tick = time.perf_counter()
        d = flights.simulate(case, policy, mode)
        flights.check_flight(d, case, policy, mode)
        elapsed = time.perf_counter() - tick
        data = remove_timers(json.loads(flights.c.encode(d)))
        result.append(dict(index=k, case=flights.digest(case), seed=case["scenario"]["seed"],
                           nsteps=len(d["steps"]), switches=d["row"]["n_switches"],
                           nlabels=len(d["labels"]), hit=d["row"]["hit"],
                           outcome=d["row"]["failure_category"], sha256=flights.digest(data),
                           digests={k: flights.digest(v) for k, v in data.items()}, seconds=elapsed))
    if engine and (not engine.inverse_calls or not engine.full_boxes):
        raise ValueError("probe did not exercise both optimizations")
    return dict(arm=ARM, backend=spec, model=policy, role=mode, results=result,
                input_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                inverse_calls=engine.inverse_calls if engine else 0,
                full_boxes=engine.full_boxes if engine else 0)


def compare(reports):
    if len(reports) < 2 or reports[0]["backend"]["mode"] != "reference":
        raise ValueError("supply reference first and at least one alternative")
    def signature(report):
        if not report["results"]:
            raise ValueError("empty report")
        return ([report[k] for k in ("arm", "model", "role", "input_sha256")],
                [{k: v for k, v in r.items() if k != "seconds"} for r in report["results"]])
    base = signature(reports[0])
    if any(signature(r) != base or r["backend"]["mode"] not in ("checked", "native")
           for r in reports[1:]):
        raise ValueError("paired trajectory, policy, label, command, or scenario mismatch")
    if len({r["backend"]["build"]["sha256"] for r in reports[1:]}) != 1:
        raise ValueError("native build changed")
    return len(base[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("manifest", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("indices", type=int, nargs="+")
    actor = run.add_mutually_exclusive_group(required=True)
    actor.add_argument("--teacher", action="store_true")
    actor.add_argument("--model", type=Path)
    run.add_argument("--labels", action="store_true")
    commands.add_parser("compare").add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "compare":
        print("IDENTICAL_FLIGHTS", compare([json.loads(p.read_bytes()) for p in args.files]))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory() as tmp:
        result = _run(args, Path(tmp))
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["backend"]["mode"], [(x["seed"], x["outcome"], round(x["seconds"], 2)) for x in result["results"]])


if __name__ == "__main__":
    main()
