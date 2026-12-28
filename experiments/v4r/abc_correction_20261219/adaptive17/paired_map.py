"""Paired, equal-area maps. One frozen OPEN policy and output root per process.

python -B -m adaptive17.paired_map {check,run,verify}
Only arms with matching panel_sha may be compared. Never used for selection.
"""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import gzip
import io
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import re
import time
import traceback

from . import contract as t, curriculum, evidence, flights, learn
from . import open_design as grid, open_initial, return_checkpoint, sequential_report
from .arm import ARM, FIXED, MORPH, PAIRED
from .contract import ROOT, c, ca, check, digest, file_sha256
from .run import hashes


TILES = tuple(f"x{x}y{y}" for x in range(-9, 17) for y in range(-6, 19))
BASE = 93500000
STRIDE = 1000
N = 100
LAYERS_PER_PACKET = 5
BLOCK = 48
SMOKE_TILES = ("x3y4", "x-9y18", "x16y-6", "x6y7")
HEX = re.compile("[a-f0-9]{64}")
FIELDS = sequential_report.FIELDS


def design(layers=N, smoke_cases=0):
    check(type(layers) is int and 1 <= layers <= N, "bad layer count")
    check(type(smoke_cases) is int and 0 <= smoke_cases <= len(TILES), "bad smoke size")
    if smoke_cases:
        tiles = (SMOKE_TILES + tuple(k for k in TILES if k not in SMOKE_TILES))[:smoke_cases]
        level, base, layers = "smoke", BASE + 100000, 1
    elif layers < N:
        tiles, level, base = TILES, "pilot", BASE + 200000
    else:
        tiles, level, base = TILES, "survey", BASE
    return dict(schema="paired-map/1", purpose=level, L2_base=base, stride=STRIDE,
                per_tile=layers, tiles=list(tiles), flight_count=layers*len(tiles),
                target_seed=grid.SEED, ranges_km=[2075, 2400], speeds_mps=[1175, 1800],
                anchor=list(grid.ANCHOR), step=list(grid.STEP), layers_per_packet=LAYERS_PER_PACKET,
                sampling="one uniform target and one new L2 field per tile per layer",
                interval="marginal 95% Wilson per tile", denominator="all registered attempts",
                training=False, selection=False, registered_final_test=False)


def sample(spec, j):
    check(type(j) is int and 0 <= j < spec["per_tile"], "bad layer")
    offset = spec["L2_base"] + j*STRIDE
    points = grid._draw(list(spec["tiles"]), 0, "evaluation", offset, panel="paired_map")
    check(len(points) == len(spec["tiles"]) and {p["tile"] for p in points} == set(spec["tiles"]),
          "wrong map coverage")
    for i, p in enumerate(points):
        case = p["case"]
        check(grid.valid_fit(p) and p["split"] == case["split"] == "evaluation"
              and p["curriculum_round"] == 0 and case["scenario"]["level"] == "L2"
              and case["scenario"]["seed"] == offset+i and case["scenario_id"] == f"L2_{offset+i}",
              "wrong map case")
    return points


def batches(spec):
    for j in range(0, spec["per_tile"], LAYERS_PER_PACKET):
        points = [p for k in range(j, min(j+LAYERS_PER_PACKET, spec["per_tile"])) for p in sample(spec, k)]
        yield f"eval_{j//LAYERS_PER_PACKET:02d}", points


def inventory(spec, seen):
    before = len(seen)
    manifest = {}
    for tag, points in batches(spec):
        t.claim(points, seen)
        manifest[tag] = digest(points)
    check(len(seen) == before + spec["flight_count"]*2, "repeated target or L2 field")
    return manifest


def _model(policy):
    t.pc.verify_policy(policy, cfg=c.CFG)
    learn.check_arm(policy)
    check(policy["seed"] == 17 and policy["drag_model"] == c.teacher_model(), "wrong policy runtime")
    return policy


def _receipt(path, done, name):
    p = path/name
    check(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(path)
          and file_sha256(p) == done["files"][name], "changed sealed parent file "+name)
    return c.read(p)


def _history(history, start, frozen):
    check(len(history) == grid.ROUNDS and history, "incomplete OPEN history")
    current = start
    accepted = []
    for r, event in enumerate(history, 1):
        gate = event["gate"]
        check(event["generation"] == r and event["champion_before"] == current
              and type(gate["accepted"]) is bool and gate["accepted"] == (not gate["reasons"])
              and not (gate["accepted"] and gate["lost"]), "invalid OPEN admission")
        return_checkpoint.validate(event, r)
        if gate["accepted"]:
            current = event["candidate"]
            accepted.append(r)
        check(event["champion_after"] == current, "OPEN parent chain mismatch")
    check(frozen["applied"] == current and frozen["accepted"] == accepted
          and frozen["models"] == {"champion": current}
          and frozen["depths"] == history[-1]["next_depths"]
          and frozen["history_sha"] == digest(history), "wrong OPEN champion")
    return current


def training():
    from . import paired_center
    src = Path(os.environ["PAIRED_OPEN_ROOT"]).resolve(strict=True)
    center = Path(os.environ["PAIRED_CENTER_ROOT"]).resolve(strict=True)
    for folder in (src, center):
        check(folder.is_dir() and not ROOT.is_relative_to(folder) and not folder.is_relative_to(ROOT),
              "map must use an independent directory")
    done = c.read(src/"complete.json")

    def get(name):
        return _receipt(src, done, name)

    ident, frozen, summary = map(get, ["identity.json", "frozen.json", "summary.json"])
    paired = paired_center.metadata()
    check(ident["id"] == digest({k: v for k, v in ident.items() if k != "id"})
          and done["experiment"] == frozen["experiment"] == summary["experiment"] == ident["id"]
          and ident["paired"] == paired and paired["arm"] == ARM == ident["environment"]["arm"]
          and frozen["teacher_sha"] == c.teacher_model()["sha256"],
          "wrong arm, center, or frozen experiment")
    check(ident["design"] == ca.json_value(curriculum.study_design(True, True))
          and ident["initial"] == ca.json_value(open_initial.SPEC)
          and ident["nominal_reference"] == ca.json_value(open_initial.nominal_reference())
          and ident["environment"] == ca.json_value(t.identity(ident["panel_sha"], workers=t.WORKERS)),
          "OPEN runtime changed")
    history = get("history.json")
    h = _history(history, paired["start"], frozen)
    check(h == summary["applied"] and HEX.fullmatch(h), "invalid frozen hash")
    model = _model(get("models/"+h+".json"))
    check(model["sha256"] == h, "model hash mismatch")

    _, seen = paired_center._cohorts()
    # Challenge and return replays intentionally reuse fitting points.
    for name in ["panels.json", "extension.json"] + [
            f"targets/r{r:02d}_{s}.json" for r in range(1, len(history)+1)
            for s in ("fit", "hold", "admit", "screen")]:
        t.claim(get(name), seen)
    opened = sorted(set(grid.CENTER_TILES).union(grid.d_as_tuple(frozen["depths"])))
    check(set(opened).issubset(TILES), "training outside declared map window")
    parent = dict(experiment=ident["id"], completion=file_sha256(src/"complete.json"),
                  history_sha=frozen["history_sha"], accepted=frozen["accepted"],
                  applied=h, opened=opened, paired=paired)
    return parent, model, seen


def bind(args):
    check(PAIRED and ARM == os.environ["ADAPTIVE17_ARM"] and curriculum.OPEN and t.space.CENTER_ONLY,
          "use paired OPEN with the center profile")
    spec = design(args.layers, args.smoke_cases)
    if args.smoke_model:
        check(spec["purpose"] == "smoke", "manual weights allowed only in smoke checks")
        model = _model(c.read(args.smoke_model))
        parent, seen = dict(smoke=True, applied=model["sha256"], opened=[]), set()
    else:
        parent, model, seen = training()
    tasks = inventory(spec, seen)
    from . import fast_aero
    body = dict(arm=ARM, paired_aero=fast_aero.identity(), design=spec, parent=parent, policy=model["sha256"],
                teacher=c.teacher_model()["sha256"], panel_sha=digest(tasks),
                initial=ca.json_value(open_initial.SPEC), nominal=digest(open_initial.nominal_reference()),
                cfg=digest(c.CFG), driver=file_sha256(Path(__file__)), manifests=tasks,
                evidence="full trajectory audited in worker; retained outcome, plans and raw digest")
    info = dict(body, id=digest(body))
    if args.mode == "check":
        t.save(ROOT/"identity.json", info)
    check(c.read(ROOT/"identity.json") == info, "map identity drift")
    return info, model


def work(case, h, key):
    """Validate every trajectory before discarding its dense time series."""
    body = None
    try:
        body = flights.simulate(case, h, c.NET)
        row = flights.check_flight(body, case, h, c.NET)
        return dict(key=key, case=digest(case), policy=h, arm=ARM, row=row,
                    trajectory_sha256=digest(body), plans=body["plans"], start=body["start_index"])
    except Exception:
        failure = dict(case=case, policy=h, arm=ARM, error=traceback.format_exc(), body=body)
        c.atom(ROOT/"errors"/key/(case["case_id"]+f"_{time.time_ns()}.json.gz"),
               gzip.compress(c.encode(failure), mtime=0))
        raise


def validate(record, point, key, info, limits):
    case = point["case"]
    h = info["policy"]
    row, plans = record["row"], record["plans"]
    check(record["key"] == key and record["arm"] == info["arm"] == ARM
          and record["case"] == digest(case) and record["policy"] == h
          and record["start"] == 1262 and HEX.fullmatch(record["trajectory_sha256"]),
          "wrong evidence identity")
    check(row["scenario_id"] == case["scenario_id"] and row["controller"]["morph"] is MORPH,
          "wrong field or geometry permission")
    evidence._row(row, case, "champion", {"models": {"champion": h}}, limits)
    check(len(plans) == row["controller"]["cycles"], "missing plans")
    for i, (tick, values) in enumerate(plans):
        check(tick == i*48 and len(values) == 6 and all(math.isfinite(x) for x in values)
              and (not FIXED or values[3:] == [0., 0., 0.]), "plan clock or permission drift")
        ca._plan(values, MORPH)
    return dict(tile=point["tile"], policy_sha256=h, **{k: row[k] for k in FIELDS},
                arm=ARM, trajectory_sha256=record["trajectory_sha256"])


def _append(folder, blocks, batch):
    data = gzip.compress(c.encode(batch), compresslevel=4, mtime=0)
    name = f"block{len(blocks):05d}_{c.sha(data)}.json.gz"
    c.atom(folder/name, data)
    check(file_sha256(folder/name) == c.sha(data), "block write error")
    blocks.append(name)
    batch.clear()


def replay(folder):
    for i, p in enumerate(sorted(folder.glob("block*"))):
        check(p.is_file() and not p.is_symlink(), "bad map block")
        raw = p.read_bytes()
        check(p.name == f"block{i:05d}_{c.sha(raw)}.json.gz", "noncontiguous or damaged map block")
        block = json.loads(gzip.decompress(raw), object_pairs_hook=flights._unique_keys)
        check(type(block) is list and 0 < len(block) <= BLOCK, "invalid block size")
        yield p.name, block


def packet(info, tag, points, limits, pool, workers):
    """Read and seal small, atomic completion blocks irrespective of dispatch order."""
    folder = ROOT/"packets"/tag
    check(digest(points) == info["manifests"][tag], "panel drift")
    job = dict(experiment=info["id"], tag=tag, points=points, policy=info["policy"])
    key = digest(job)
    plan = dict(job, key=key)
    if pool is not None:
        t.save(folder/"jobs.json", plan)
    check(c.read(folder/"jobs.json") == plan, "packet jobs changed")
    expected = {p["case"]["case_id"]: p for p in points}
    check(len(expected) == len(points), "repeated case id")
    result, blocks = {}, []

    def accept(item, ticket):
        check(ticket in expected and ticket not in result and item["row"]["case_id"] == ticket,
              "unknown or repeated map result")
        result[ticket] = validate(item, expected[ticket], key, info, limits)

    for name, data in replay(folder):
        for item in data:
            accept(item, item["row"]["case_id"])
        blocks.append(name)
    sealed = folder/"receipt.json"
    if sealed.exists() or pool is None:
        check(sealed.exists() and len(result) == len(points), "incomplete sealed map packet")
    else:
        missing = iter(k for k in expected if k not in result)
        batch, pending = [], {}
        print("MAP_PHASE", tag, "done", len(result), "of", len(points), flush=True)
        try:
            while len(result) < len(points):
                while len(pending) < workers*2:
                    ticket = next(missing, None)
                    if ticket is None:
                        break
                    case = expected[ticket]["case"]
                    pending[pool.submit(work, case, info["policy"], key)] = ticket
                check(pending and not (ROOT/"STOP").exists(), "STOP or incomplete queue")
                for future in wait(pending, return_when=FIRST_COMPLETED)[0]:
                    ticket = pending.pop(future)
                    item = future.result()
                    accept(item, ticket)
                    batch.append(item)
                    if len(batch) == BLOCK:
                        _append(folder, blocks, batch)
                        print("MAP_BLOCK", tag, len(result), len(points), flush=True)
        finally:
            for future in pending:
                future.cancel()
            if batch:
                _append(folder, blocks, batch)
    rows = [result[ticket] for ticket in expected]
    receipt = dict(key=key, n=len(rows), rows=digest(rows), blocks=blocks)
    if pool is not None:
        t.save(sealed, receipt)
    check(c.read(sealed) == receipt, "changed map receipt")
    return rows


def intervals(hits, n):
    check(0 <= hits <= n and n > 0, "invalid hits")
    z = 1.959963984540054
    p = hits/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return (center-half if hits else 0., center+half if hits < n else 1.)


def summarize(rows, spec, opened):
    n = spec["per_tile"]
    total = spec["flight_count"]
    check(len(rows) == total == len({v["case_id"] for v in rows}) == len({v["seed"] for v in rows}),
          "incomplete or duplicate map records")
    groups = defaultdict(list)
    for row in rows:
        check(all(type(row[k]) is bool for k in ("failed", "physical_violation", "hit"))
              and all(math.isfinite(row[k]) for k in ("G", "wall_s", "min_margin", "t_end"))
              and (not row["physical_violation"] or row["failed"])
              and row["hit"] == (row["failure_category"] == "COMPLETED_HIT")
              and not (row["hit"] and row["failed"]), "invalid map outcome")
        groups[row["tile"]].append(row)
    check(set(groups) == set(spec["tiles"]) and all(len(v) == n for v in groups.values()),
          "map tile denominator")
    result = []
    for k in spec["tiles"]:
        x, y = grid.indices(k)
        a, b, u, v = grid.bounds(k)
        check(all(a <= z["target_range_km"] < b and u <= z["target_speed_mps"] < v for z in groups[k]),
              "map geographic mismatch")
        m = t.metrics(groups[k])
        lo, hi = intervals(m["hits"], n)
        cats = m.pop("categories")
        misses = cats.get("COMPLETED_MISS", 0)
        check(m["hits"] == cats.get("COMPLETED_HIT", 0)
              and 0 <= m["physical"] <= m["failed"] <= n-m["hits"]
              and m["hits"]+m["failed"]+misses == n, "failure classification")
        result.append(dict(tile=k, x=x, y=y, range_lo=a, range_hi=b, speed_lo=u, speed_hi=v,
                           hit_rate=m["hits"]/n, low95=lo, high95=hi, completed_miss=misses,
                           trained=k in opened, **m))
    return result


def _csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf8")


def execute(info, pool, workers):
    limits = evidence.audit.validate_paired_config(c.CFG)
    rows = []
    spec = info["design"]
    for tag, points in batches(spec):
        check(not (ROOT/"STOP").exists(), "STOP")
        part = packet(info, tag, points, limits, pool, workers)
        rows.extend(part)
        print("MAP_ATTESTED", ARM, tag, len(rows), spec["flight_count"], flush=True)
    check({p.name for p in (ROOT/"packets").iterdir()} == set(info["manifests"]), "unexpected packet")
    tiles = summarize(rows, spec, info["parent"]["opened"])
    summary = dict(id=info["id"], arm=ARM, panel_sha=info["panel_sha"], policy=info["policy"],
                   purpose=spec["purpose"], tiles=len(tiles), per_tile=spec["per_tile"],
                   overall=t.metrics(rows), trajectory_wall_s=math.fsum(v["wall_s"] for v in rows))
    files = {"cases.csv": _csv(rows), "tiles.csv": _csv(tiles), "summary.json": c.encode(summary)}
    for name, data in files.items():
        if pool is not None:
            c.atom(ROOT/name, data)
        check((ROOT/name).read_bytes() == data, "map report changed "+name)
    return summary


def main(args):
    check(not (ROOT/"STOP").exists() and 1 <= args.workers <= t.WORKERS, "STOP or bad workers")
    info, model = bind(args)
    if args.mode == "check":
        print("PAIRED_MAP_READY", ARM, info["panel_sha"], info["design"]["flight_count"], flush=True)
        return
    done = ROOT/"complete.json"
    if args.mode == "verify":
        record = c.read(done)
        check(record["files"] == hashes(ROOT) and record["id"] == info["id"]
              and flights.model(info["policy"]) == model, "map archive changed")
        summary = execute(info, None, args.workers)
        check(summary == record["summary"], "map summary changed")
        print("PAIRED_MAP_VERIFIED", ARM, summary, flush=True)
        return
    check(not done.exists(), "map already completed")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job and info["design"]["purpose"] == "smoke":
        cpus, job = min(4, os.cpu_count() or 1), "local-smoke"
    check((job.isdecimal() or job == "local-smoke" and info["design"]["purpose"] == "smoke")
          and args.workers <= cpus and (not hasattr(os, "sched_getaffinity")
          or len(os.sched_getaffinity(0)) >= args.workers), "map worker allocation")
    t.save(ROOT/"jobs"/f"{job}.json", dict(job=job, id=info["id"], arm=ARM, workers=args.workers))
    check(flights.publish_model(model) == info["policy"], "frozen policy changed")
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"),
                             initializer=curriculum.init_worker, initargs=(info["paired_aero"],)) as pool:
        summary = execute(info, pool, args.workers)
    t.save(done, dict(id=info["id"], job=job, summary=summary, files=hashes(ROOT)))
    print("PAIRED_MAP_COMPLETE", ARM, summary, flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "run", "verify"))
    parser.add_argument("--workers", type=int, default=t.WORKERS)
    parser.add_argument("--layers", type=int, default=N, help="100 for survey, 1..99 for pilot")
    parser.add_argument("--smoke-cases", type=int, default=0, help="small separate panel, never for plots")
    parser.add_argument("--smoke-model", type=Path, help="optionally supply a validated paired smoke policy")
    args = parser.parse_args()
    for key in ("PAIRED_OPEN_ROOT", "PAIRED_CENTER_ROOT"):
        if os.environ.get(key):
            path = Path(os.environ[key]).resolve()
            check(not ROOT.is_relative_to(path) and not path.is_relative_to(ROOT), "map root overlaps parent")
    if args.mode == "check":
        ROOT.mkdir(exist_ok=True, parents=True)
    check(ROOT.is_dir() and (args.mode == "check" or (ROOT/"identity.json").is_file()), "run check first")
    with (ROOT/"lock").open("a+") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args)


if __name__ == "__main__":
    cli()
