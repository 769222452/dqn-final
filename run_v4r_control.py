"""One-process replay of the merged V4R morphing research policies.

This entry point never trains, publishes a policy, reads a final holdout, or
submits a job. Run each invocation in a fresh interpreter.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DRIVER = ROOT / "experiments/v4r/abc_correction_20261219"
BASE = DRIVER.parent / "selector_p"
STUDY = BASE / "distill34"
REPORTS = STUDY / "reports/stage76"
LOCK = BASE / "integration.json"
LOCK_SHA = "6e3c12168fa94803dc5c58d8878666606ab00e172ab13a9b67c794424f7502dd"
ARMS = ("I", "T", "J", "F", "K", "L")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return sha(json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode())


def verify():
    """Only the standard library is needed for this offline check."""
    require(sha(LOCK.read_bytes()) == LOCK_SHA, "integration manifest changed")
    files = read(LOCK)["files"]
    for name, expected in files.items():
        require(sha((ROOT / name).read_bytes()) == expected, "changed file: " + name)
    p = read(BASE / "retained.json")
    model = read(STUDY / "freeze/confirm.json")
    for name, expected in p["files"].items():
        require(sha((BASE / name).read_bytes()) == expected, "P profile drift: " + name)
    for name, expected in model["modules"].items():
        require(sha((STUDY / (name + ".py")).read_bytes()) == expected, "J drift: " + name)
    z = model["binding"]
    require(model["entry"] == "timed39" and model["name"] == "confirm" and
            digest(model["policy"]) == model["policy_sha"] and
            sha((STUDY / "protocol.md").read_bytes()) == model["protocol"] and
            sha((STUDY / "cohorts/index.json").read_bytes()) == model["cohorts"],
            "policy or protocol mismatch")
    require([z[k] for k in ("model", "open", "cfg", "rule", "p", "physical", "driver")] ==
            [p["model"], p["opening"], p["cfg"], "P", sha((BASE / "retained.json").read_bytes()),
             p["physics"], p["driver"]], "parent mismatch")
    for path in (BASE / "retained.py", STUDY / "bench.py"):
        require(sha(path.read_bytes()) == z["files"][path.name], "source " + path.name)
    panels = {k: read(REPORTS / (k + ".json")) for k in ("dev", "refine")}
    for tag, n in (("dev", 544), ("refine", 816)):
        s = panels[tag]
        require(s["parent"] == digest(model) and len(s["tasks"]) == n and
                len({x["seed"] for x in s["tasks"]}) == n, "changed panel: " + tag)
    recipes = dict(panels["dev"]["recipes"])
    require(recipes["F"] == panels["refine"]["recipes"]["F"], "different F policies")
    recipes["L"] = panels["refine"]["recipes"]["L"]
    require([recipes[a]["version"] for a in "FKL"] == [81, 81, 83], "recipe version")
    return model, panels, recipes


def find_case(panels, seed):
    matches = [(k, x) for k, s in panels.items() for x in s["tasks"] if x["seed"] == seed]
    require(len(matches) == 1, "expected one registered dev/refine seed")
    return matches[0]


def start(model, mode):
    # Resolve all project and cache paths relative to this checkout, even when
    # the caller is in another directory. No historical scheduler is imported.
    cache = ROOT / ".cache/v4r-control"
    paths = BASE / "study"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    for key in ("TARGET_RL_LIBRARY", "AOA_OBJECTIVE", "AOA_SURROGATE", "AOA_SAFETY_VARIANT",
                "V4R_LOCAL_SIM", "ARS17_ROOT", "EARLY17_ROOT"):
        os.environ.pop(key, None)
    os.environ.update(LABEL_SRC=str(ROOT), ADAPTIVE17_ROOT=str(paths), ADAPTIVE17_ARM="morph",
                      ADAPTIVE17_PROFILE="center", ADAPTIVE17_OPEN="1", ADAPTIVE17_PAIRED_WORKERS="48",
                      CERTIFIED_FLIGHT_REQUIRE_COMPILED="1", PAIRED_CENTER_ROOT=str(paths / "center"),
                      PAIRED_OPEN_ROOT=str(paths / "open"), MPLBACKEND="Agg", ADAPTIVE17_AERO=mode,
                      ADAPTIVE17_KERNEL_DIR=str(cache / "kernel"), P34_DATA=str(cache / "p34"),
                      P76_DATA=str(cache / "p76"))
    sys.path[:0] = [str(p) for p in (STUDY, BASE, DRIVER, ROOT / "src", ROOT)]
    import bench
    import student34
    import retained
    from certified_flight import codegen
    from adaptive17 import fast_aero
    import base30
    import selector32

    profile = retained.verify_profile()
    cc = codegen.compiler()
    require(cc is not None, "GCC is required for the compiled flight and full-library kernel")
    fast_aero.build(cache / "kernel", cc)
    identity = fast_aero.identity()
    build = model["binding"]["backend"]["build"]
    require(all(identity["build"][k] == build[k] for k in ("source_sha256", "abi")), "kernel")
    base30.boot()
    f = base30.f
    sim = f.ca.runtime()
    native = fast_aero.install(sim, morph=True, expected=identity)
    require(native is not None and f.PAIRED and f.MORPH and f.ca.Flight._open_joint_initial
            and len(sim.db.candidates) == 2091 and base30.c.PIN == profile["physics"]
            and f.digest(base30.c.CFG) == profile["cfg"] and base30.H == profile["model"]
            and base30.c.teacher_model()["sha256"] == model["binding"]["teacher"]
            and base30.c.CFG["actions"]["morph_levels"] == profile["levels"]
            and digest(base30.D["opening"]) == profile["opening"], "flight profile drift")

    # The immutable research modules import runtime by value. Bind the three
    # references in this CLI process only, after validating the local simulator.
    def runtime():
        return base30, selector32, native, identity

    bench.runtime = student34.runtime = retained.runtime = runtime
    return identity


def compare_archive(panel, seed, arm, result):
    # Historical runs span operating systems. Never equate close endpoints with
    # identical trajectories. A non-matching full digest stays visible.
    p = REPORTS / "paired" / panel / "endpoints.csv"
    with p.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["key"] == seed + "_" + arm]
    if not rows:
        require(arm not in read(REPORTS / (panel + ".json"))["arms"], "missing reference")
        return None
    require(len(rows) == 1, "duplicate archived flight")
    ref = rows[0]
    discrete = ("hit", "reason", "violation", "certificates", "passed", "switch",
                "truth_violating_steps", "final_signal", "trigger", "intervention", "violations")
    delta = {k: abs(result[k] - float(ref[k])) for k in ("d", "v", "G", "q_peak_kpa", "time")}
    return dict(sequence_exact=result["sequence"] == ref["sequence"],
                different_fields=[k for k in discrete if ref[k] != str(
                    "" if result[k] is None else result[k])], absolute_difference=delta)


def replay(model, recipes, panel, task, arm):
    import bench
    import student34
    from safety63 import evidence

    x = bench.normalized(task)
    require(x == task, "registered task changed")
    if arm in ("I", "T"):
        u = bench.ref(x, arm)
    else:
        import pulse76
        import timed39
        parent = pulse76.verify_parent(model)
        actor = timed39.actor(parent)
        if arm in ("F", "K", "L"):
            if arm == "L":
                import reserve83 as correction
            else:
                import select81 as correction
            actor = correction.actor(actor, parent, recipes[arm]["config"])
        u = student34.fly(x, actor)
        require(u["restart_s"] == 0, "expected a complete rollout")
    result = evidence(u)
    result["sequence"] = digest([u["data"][k] for k in ("plans", "requests", "execution", "steps")])
    comparison = compare_archive(panel, x["seed"], arm, result)
    return dict(panel=panel, case=x, arm=arm, result=result, archive=comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="check frozen inputs only")
    for cmd, arms in (("smoke", ("A", "P")), ("replay", ARMS)):
        p = commands.add_parser(cmd)
        p.add_argument("--arm", choices=arms, required=True)
        p.add_argument("--aero", choices=("native", "checked"), default="native")
        if cmd == "replay":
            p.add_argument("--seed", required=True, help="registered development seed")
    args = parser.parse_args()
    model, panels, recipes = verify()
    if args.command == "verify":
        print(json.dumps(dict(integration=LOCK_SHA, frozen_J=digest(model),
                              modules=len(model["modules"]), arms=ARMS)))
        return
    if args.command == "replay":
        panel, task = find_case(panels, args.seed)
    identity = start(model, args.aero)
    if args.command == "smoke":
        import retained
        retained.smoke(args.arm)
        return
    data = replay(model, recipes, panel, task, args.arm)
    data.update(integration=LOCK_SHA, backend=identity)
    print(json.dumps(data, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
