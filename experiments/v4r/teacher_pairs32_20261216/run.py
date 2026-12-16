"""Replay already recorded teacher suggestions on the unchanged certified student chain."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import argparse
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback

import numpy as np

from experiments.v4r.paired_admission_20261216 import actors
from experiments.v4r.paired_admission_20261216.contract import (
    CFG, RULES, ROOT, runtime, teacher_model, LABEL)
from target_rl import config
from target_rl.plan_evidence import restore_flight, flight_result, json_value
from target_rl.plan_identity import content_hash, dependency_manifest, runtime_versions
from target_rl.v4r import policy_control as pc, recovery_branch as rb
from target_rl.v4r.validation import validate_outcome
from .protocol import (PANEL, PANEL_FILE, POLICY, POLICY_FILE, INDEX, BINDING, TRAIN, CONFIG,
                       DESIGN, correction_index, compare_baseline, task_names, check, dump, read, sha)


def save(path, value):
    buf = dump(json_value(value))
    if path.suffix == ".gz":
        buf = gzip.compress(buf, compresslevel=3, mtime=0)
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("xb") as f:
        f.write(buf)
    check(not path.exists(), "refuse overwrite")
    os.replace(temp, path)
    return sha(buf)


def load(path, digest):
    blob = path.read_bytes()
    check(sha(blob) == digest, "changed compressed data")
    return json.loads(gzip.decompress(blob))


def init(path, parent, eid):
    global DEST, MODEL, EID
    DEST, EID = path, eid
    MODEL = pc.verify_policy(read(parent, POLICY_FILE), cfg=CFG)
    check(MODEL["sha256"] == POLICY and MODEL["drag_model"]["sha256"] == teacher_model()["sha256"],
          "unexpected frozen policy")
    check(content_hash(config.load()) == CONFIG, "resolved config drift")
    runtime()


def capture(case, source, source_hash):
    t0 = time.monotonic()
    key = case["case_id"]
    log = load(source, source_hash)
    record = log["data"]
    check(log["sha256"] == sha(dump(record)) and record["batch"] == BINDING
          and record["case_sha256"] == content_hash(case), "incorrect training record")
    actors.validate_record(record, case, LABEL, POLICY, True)
    env = actors.Flight(case, True)
    net = actors.Student(env, MODEL)
    index = correction_index(record["labels"])
    item = dict(case=key, experiment=EID, original_sha=source_hash, index=index, checkpoints={},
                reference=record["row"], reference_plan_sha=sha(dump(record["plans"])))
    for j in ([0, index] if index is not None else [0]):
        while env.t < j*pc.CYCLE and not env.done:
            action = net.action(env)
            env.step(action)
        check(not env.done and env.t == j*pc.CYCLE and net.cycles == j, "undue decision")
        check(json_value(env.log) == record["steps"][:16*j] and
              env.execution_log == record["execution"][:16*j] and
              net.decision_log == record["requests"][:4*j], "prefix replay diverged")
        obs, raw, target, grade, detail = record["labels"][j]
        previous = pc.U0 if j == 0 else net.u
        check(np.array_equal(pc.observe(env, net.learned, previous), obs), "teacher state mismatch")
        check(np.array_equal(net.plan(env), record["plans"][j][1]), "student plan mismatch")
        snap = rb.capture_branch(env, net, EID)
        rb.verify_branch(snap, MODEL, EID)
        rb.candidate_in_deployed_box(snap, MODEL, target)
        if j:
            rb.candidate_in_deployed_box(snap, MODEL, previous)
        cp = "initial" if not j else "correction"
        state_file = DEST / key / (cp + ".json.gz")
        item["checkpoints"][cp] = dict(j=j, label=grade, raw=raw, target=target,
             student=record["plans"][j][1], prior=None if not j else previous.tolist(),
             t=env.t, state_id=snap["id"], snapshot=snap["snapshot_hash"],
             state_sha=save(state_file, snap), obs_hash=sha(dump(obs)))
    item["wall_s"] = time.monotonic()-t0
    return save(DEST/key/"capture.json", item), index


def run_leg(key, role, capture_hash, source):
    start = time.monotonic()
    folder = DEST/key
    item = read(folder/"capture.json", capture_hash)
    name, arm = role.split("_")
    cp = item["checkpoints"][name]
    state = load(folder/(name+".json.gz"), cp["state_sha"])
    rb.verify_branch(state, MODEL, EID)
    check(state["id"] == cp["state_id"] and item["experiment"] == EID and item["case"] == key,
          "snapshot association drift")
    env = restore_flight(state["flight"])
    check(not env.phys and env.morph, "wrong execution chain")
    env.execution_log = []
    net = actors.Student(env, MODEL)
    memory = state["controller"]
    net.u = None if memory["u"] is None else np.asarray(memory["u"], float).copy()
    net.next_cycle = memory["next_cycle"]
    net.cycles = memory["cycles"]
    check(np.array_equal(net.plan(env), cp["student"]), "restored student mismatch")
    if arm != "student":
        override = cp["target"] if arm == "teacher" else cp["prior"]
        net.u = rb.candidate_in_deployed_box(state, MODEL, override).copy()
        net.next_cycle = float(env.t)+pc.CYCLE
        net.cycles += 1
    plans, states = [], []
    while not env.done:
        t = float(env.t)
        action = net.action(env)
        if t % pc.CYCLE == 0:
            plans.append([t, net.u.tolist()])
        env.step(action)
        states.append([float(env.t), *env.x, env.n_switches, env.reason])
    result = flight_result(env, time.monotonic() - start)
    validate_outcome(result, context=f"{key}:{role}", cfg=CFG)
    expected = {"teacher":cp["target"], "student":cp["student"], "keep":cp["prior"]}[arm]
    check(plans[0][1] == expected, "first plan not applied")
    leg = json_value(dict(schema="pair32-leg/1", experiment=EID, case=key, role=role,
                 state_id=state["id"], snapshot=state["snapshot_hash"], capture_sha=capture_hash,
                 policy=POLICY, row=result, plans=plans, states=states, requests=net.decision_log,
                 execution=env.execution_log, wall_s=time.monotonic()-start, differences=[]))
    if arm == "student":
        reference = load(source, item["original_sha"])["data"]
        leg["differences"] = compare_baseline(leg, reference, cp["j"])
    digest = save(folder/(role+".json.gz"), leg)
    return dict(key=key, role=role, sha256=digest, capture=capture_hash, state=state["id"],
                differences=leg["differences"], hit=bool(result["hit"]), G=result["G"],
                outcome=result["failure_category"], seconds=leg["wall_s"])


def inputs(arg):
    check(content_hash(config.load()) == CONFIG == content_hash(CFG), "wrong config")
    deps = dependency_manifest(CFG, ROOT, active_only=True)
    check(deps["sha256"] == RULES["physical"] and deps["candidate_count"] == 2091
          and deps["candidate_mode"] == "all" and CFG["chain"]["true_ocp_fallback"]
          and not deps["runtime"]["safety_options"]["lookahead_enabled"], "changed dependencies")
    panel = read(arg.panel, PANEL_FILE)
    check(panel["sha256"] == PANEL and len(panel["rows"]) == 32 and
          len({p["scenario"] for p in panel["rows"]}) == 32, "changed panel")
    hist = arg.history
    train = read(hist/"app/train.json")
    check(content_hash(train) == TRAIN, "different training scenarios")
    cases = {r["case_id"]:r for r in train}
    folder = hist/"results/morph/round_09"
    idx = read(folder/"index.json", INDEX)
    bind = read(folder/"binding.json")
    check(idx["binding"] == bind["binding"] == BINDING and bind["actor"] == POLICY and
          content_hash({k:v for k,v in bind.items() if k!="binding"}) == BINDING,
          "batch identity mismatch")
    raw = {r["case_id"]: r["record_sha256"] for r in idx["records"]}
    model = hist/"results/morph/policy_v09.json"
    p = pc.verify_policy(read(model, POLICY_FILE), cfg=CFG)
    check(p["sha256"] == POLICY and p["seed"] == DESIGN["seed"] and
          [x["round"] for x in p["fit_identity"]["plan_data"]] == list(range(9)), "not frozen v9")
    specs = {}
    for x in panel["rows"]:
        k = x["case"]
        check(k in raw and cases[k]["scenario_id"] == x["scenario"] and
              x["fold"] == "fit" and k[:-2] not in p["holdout_scenarios"], "nonfit panel case")
        specs[k] = (cases[k], folder/"records"/(k+".json.gz"), raw[k])
    check(len(specs) == 32, "duplicate panel case")
    return model, specs, dict(design=DESIGN, panel=panel, physical=deps["sha256"],
        source=arg.source, config=CFG, policy_file=POLICY_FILE, versions=runtime_versions(),
        scripts={p.name:sha(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")},
        workers=arg.workers, inputs={k:x[2] for k,x in specs.items()})


def run(arg):
    out = arg.out
    check(1 <= arg.workers <= min(48, len(os.sched_getaffinity(0))), "insufficient CPU affinity")
    model, specs, manifest = inputs(arg)
    manifest["id"] = sha(dump(manifest))
    out.mkdir(exist_ok=False)
    save(out/"manifest.json",manifest)
    start = time.monotonic()
    print("PANEL_READY", manifest["id"], len(specs), flush=True)
    pool = ProcessPoolExecutor(max_workers=arg.workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=init, initargs=(out,model,manifest["id"]))
    pending, captures, rows = {}, {}, []
    try:
        for key, spec in specs.items():
            (out/key).mkdir()
            pending[pool.submit(capture,*spec)] = (key, "capture")
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                key, role = pending.pop(f)
                if role == "capture":
                    h, index = f.result()
                    captures[key] = dict(sha256=h,index=index)
                    for name in task_names(index):
                        pending[pool.submit(run_leg,key,name,h,specs[key][1])] = (key,name)
                    print("CAPTURE", key, index, flush=True)
                else:
                    row = f.result()
                    rows.append(row)
                    print("RETURN",len(rows),key,role,row["outcome"],row["differences"],flush=True)
        check(len(captures)==32 and len(rows)==sum(len(task_names(r["index"])) for r in captures.values()),
              "incomplete ledger")
        save(out/"index.json",dict(id=manifest["id"],captures=captures,rows=rows,
                                  wall_s=time.monotonic()-start))
        print("REPLAYS_FINISHED",len(rows),flush=True)
    except BaseException:
        save(out/"error.json",dict(traceback=traceback.format_exc()))
        for job in pending:
            job.cancel()
        for child in list((pool._processes or {}).values()):
            if child.is_alive():
                child.terminate()
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("history","panel","out"):
        parser.add_argument("--"+k, type=Path,required=True)
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--source",required=True)
    run(parser.parse_args())
