"""Interleaved flight queues with per-arm, per-model evidence and atomic publication."""

import gzip
import itertools
import json
import multiprocessing as mp
import os
import re
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from target_rl.plan_identity import content_hash, file_sha256
from . import paired_evidence as audit
from . import dual

from experiments.v4r.paired_admission_20261216.actors import fly, validate_record
from .contract import (
    CFG,
    LABEL,
    LOCK,
    NET,
    RULES,
    check,
    encode,
    read,
    runtime,
    sha,
    teacher_model,
)
from .diagnostics import latency


def utc():
    return datetime.now(timezone.utc).isoformat()


def atom(path, b, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        check(path.read_bytes() == b, "existing record differs " + str(path))
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".publish-", delete=False) as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    try:
        if replace:
            os.replace(f.name, path)
        elif os.name == "nt":
            # Windows rename fails on an existing destination, including on exFAT.
            os.rename(f.name, path)
        else:
            os.link(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def save(path, d, replace=False):
    atom(path, encode(d) + b"\n", replace)


def progress(root, phase, **detail):
    d = dict(time=utc(), phase=phase, **detail)
    print(json.dumps(d, ensure_ascii=False, allow_nan=False), flush=True)
    with (root / "events.jsonl").open("ab") as f:
        f.write(encode(d) + b"\n")
        f.flush()
    save(root / "progress.json", d, True)


def init_worker(models):
    global active
    active = {}
    for k, m in models.items():
        if m and "head_pair" in m:
            from .head_panel import verify_pair

            verify_pair(m)
            active[k] = m
        else:
            active[k] = dual.verify(m) if m else None
    runtime()


def payload(path, case, method, binding, actor_hash, morph):
    b = path.read_bytes()
    w = audit.strict_json(gzip.decompress(b).decode("utf8"))
    d = w["data"]
    check(
        w["sha256"] == sha(encode(d))
        and d["batch"] == binding
        and d["case_sha256"] == content_hash(case),
        "record integrity " + str(path),
    )
    validate_record(d, case, method, actor_hash, morph)
    return d, sha(b)


def work(args):
    arm, folder, method, case, binding, actor_hash = args
    key = case["case_id"]
    folder = Path(folder)
    path = folder / "records" / (key + ".json.gz")
    morph = arm == "morph"
    try:
        policy = active[folder.name, arm]
        check(
            (None if policy is None else policy["sha256"]) == actor_hash, "worker policy mismatch"
        )
        if not path.exists():
            # Independent flights must not inherit another trial's certificate.
            from target_rl.chain import core

            core(False)["certifier"].cache.clear()
            if policy and "head_pair" in policy:
                from .head_panel import DiagnosticStudent

                check(method == NET and morph, "head pair outside a diagnostic")
                d = fly(case, method, policy, morph, student=DiagnosticStudent)
            elif dual.is_dual(policy):
                d = fly(case, method, policy, morph, student=dual.DualStudent)
            else:
                d = fly(case, method, policy, morph)
            if policy and "head_pair" in policy:
                d["row"]["controller"]["diagnostic_case_sha256"] = content_hash(case)
            d.update(batch=binding, case_sha256=content_hash(case))
            validate_record(d, case, method, actor_hash, morph)
            atom(
                path,
                gzip.compress(
                    encode(dict(data=d, sha256=sha(encode(d)))), compresslevel=3, mtime=0
                ),
            )
        d, h = payload(path, case, method, binding, actor_hash, morph)
        row = d["row"]
        row["record_sha256"] = h
        return arm, row
    except BaseException:
        save(
            folder / "errors" / (key + ".json"),
            dict(
                time=utc(),
                case=key,
                job=os.getenv("SLURM_JOB_ID"),
                traceback=traceback.format_exc(),
            ),
        )
        raise


def receipt(d):
    return {
        k: d[k]
        for k in (
            "case_id",
            "method",
            "hit",
            "G",
            "t_end",
            "failure_category",
            "n_switches",
            "wall_s",
            "record_sha256",
        )
    }


def is_area_pilot(meta):
    return meta.get("variant") == "balanced" and bool(meta.get("area_pilot"))


def pilot_entry(meta, name, method):
    """Resolve the same sealed count and digest at dispatch and at fit time."""
    check(is_area_pilot(meta), "not an area pilot")
    design = meta["design"]
    if method == LABEL:
        check(re.fullmatch(r"round_[0-9]{2}", name), "invalid collection")
        i = int(name[-2:])
        check(i < design["rounds"] == len(design["train"]), "invalid collection")
        return design["train"][i]
    check(method == NET and name in ("probe_v01", "probe_v02"), "invalid probe")
    i = int(name[-2:]) - 1
    check(i < len(design.get("probe", [])), "unregistered probe")
    return design["probe"][i]


def expected_digest(meta, name, method):
    if "core_batch" in meta:
        e=meta["core_batch"]
        check(e["name"]==name and e["mode"]==method and meta["design"]["name"]=="L2-core-readiness-v1",
              "invalid core batch")
        return e["cases_sha256"]
    if name.startswith("probe_v") or (is_area_pilot(meta) and method == LABEL):
        return pilot_entry(meta, name, method)["cases_sha256"]
    if "diagnostic" in meta:
        check(method == NET and name in meta["diagnostic"]["batches"], "invalid diagnostic batch")
        return meta["diagnostic"]["batches"][name]
    design = meta["design"]
    parts = re.fullmatch(r"(round_|development_v|parent_v|candidate_v)([0-9]{2})", name)
    check(parts and method in (LABEL, NET), "invalid stage")
    prefix, n = parts[1], int(parts[2])
    check((method == LABEL) == (prefix == "round_"), "wrong stage role")
    if method == LABEL:
        check(0 <= n < design["rounds"], "invalid collection")
        refresh = RULES["variants"][meta["variant"]]["refresh"]
        entry = design["train"][n if refresh else 0]
    elif prefix == "development_v":
        check(1 <= n <= design["rounds"], "invalid development")
        entry = design["dev"]
    else:
        check(2 <= n <= design["rounds"], "invalid admission")
        entry = design["gate"][n - 2]
    return entry["cases_sha256"]


def prepare(root, meta, name, method, cohort, policy):
    arm = root.name
    check(
        arm in ("fixed", "morph") and ((policy is None) == (name == "round_00")), "bad batch role"
    )
    morph = arm == "morph"
    folder = root / name
    check(not (folder / "errors").exists(), "prior error")
    if "head_panel" not in meta and policy is not None:
        check("head_pair" not in policy, "diagnostic model in a regular batch")
    expected_n = 800
    if "core_batch" in meta:
        expected_n = meta["core_batch"]["n"]
    elif name.startswith("probe_v") or (is_area_pilot(meta) and method == LABEL):
        expected_n = pilot_entry(meta, name, method)["n"]
    elif meta.get("variant") == "balanced":
        design = meta["design"]
        if method == LABEL:
            expected_n = design["train"][0]["n"]
        elif name.startswith("development_v"):
            expected_n = design["dev"]["n"]
        else:
            expected_n = design["gate"][int(name[-2:]) - 2]["n"]
    elif "diagnostic" in meta:
        expected_n = meta["diagnostic"]["batch_size"]
    elif method == LABEL and name != "round_00" and meta.get("variant") == "fresh":
        expected_n = 600
    check(
        len(cohort) == expected_n and content_hash(cohort) == expected_digest(meta, name, method),
        "unregistered cohort or different experiment split",
    )
    audit.validate_manifest(cohort, [method])
    seeds = {c["scenario"]["seed"] for c in cohort}

    def disjoint(actor):
        check(seeds.isdisjoint(int(k.rsplit("_", 2)[1]) for k in actor["fit_cases"]), "fit overlap")

    disjoint(teacher_model())
    if "core_batch" in meta:
        from .core_pilot import validate_actor
        check(morph, "wrong core permission")
        validate_actor(meta, name, cohort, policy)
    elif "head_panel" in meta:
        from .head_panel import verify_pair

        check(method == NET and morph and policy is not None, "head panel is evaluation-only")
        verify_pair(policy)
        check(policy["sha256"] == meta["head_panel"][name], "wrong head combination")
        for source in policy["head_pair"]:
            disjoint(source)
    elif "correction_pilot" in meta:
        info = meta["correction_pilot"]
        check(
            method == NET
            and morph
            and policy is not None
            and dual.is_dual(policy)
            and dual.verify(policy)["sha256"] == info["candidate"]
            and dual.primary(policy)["sha256"] == info["source"]
            and policy["fit_identity"]["experiment"] == info["original_experiment"],
            "wrong correction pilot",
        )
        disjoint(policy)
    elif policy is not None:
        if dual.is_dual(policy):
            check(meta.get("correction_mode") == "dual", "dual checkpoint in uniform collection")
            dual.verify(policy)
        fit = policy["fit_identity"]
        expected_id = meta["id"]
        if "diagnostic" in meta:
            expected_id = RULES["reference"]["experiment"]
            check(policy["sha256"] == RULES["reference"][arm]["sha256"], "unregistered reference")
        check(
            fit.get("geometry_lock") == (None if morph else LOCK)
            and fit["experiment"] == expected_id
            and policy["seed"] == meta["seed"]
            and policy["drag_model"]["sha256"] == meta["teacher"],
            "actor identity",
        )
        if method == NET:
            disjoint(policy)
    model = policy["sha256"] if policy is not None else None
    manifest = dict(
        experiment=meta["id"],
        name=name,
        mode=method,
        actor=model,
        cases_sha256=content_hash(cohort),
        seed=meta["seed"],
        morph=morph,
        arm=arm,
        geometry=None if morph else LOCK,
        n=len(cohort),
        teacher=teacher_model()["sha256"] if method == LABEL else None,
    )
    bound = content_hash(manifest)
    save(folder / "binding.json", dict(**manifest, binding=bound))
    (folder / "records").mkdir(exist_ok=True)
    return [(arm, str(folder), method, c, bound, model) for c in cohort]


def check_stop(root):
    if (root / "STOP").exists():
        raise RuntimeError("manual stop")


def read_rows(root, name, method, cohort, meta, policy):
    folder = root / name
    check((folder / "binding.json").is_file(), "missing batch binding")
    checks = prepare(root, meta, name, method, cohort, policy)
    idx = read(folder / "index.json")
    check(
        idx["binding"] == checks[0][4]
        and idx["flights_sha256"] == file_sha256(folder / "flights.jsonl"),
        "changed batch",
    )
    seq = [
        audit.strict_json(l)
        for l in (folder / "flights.jsonl").read_text(encoding="utf8").splitlines()
    ]
    check(
        [receipt(r) for r in seq] == idx["records"] and len(seq) == len(cohort), "rows versus index"
    )
    for r, arg in zip(seq, checks, strict=True):
        check(
            r["case_id"] == arg[3]["case_id"]
            and r["controller"].get("policy_sha256") == arg[5]
            and r["controller"]["kind"] == method
            and (root.name != "fixed" or r["n_switches"] == 0),
            "row actor or geometry",
        )
    audit.require_valid(audit.audit_rows(seq, [method], cohort, cfg=CFG), expected=len(cohort))
    check(
        {p.name for p in (folder / "records").glob("*.json.gz")}
        == {r["case_id"] + ".json.gz" for r in seq},
        "unexpected case files",
    )
    for r, arg in zip(seq, checks, strict=True):
        path = folder / "records" / (r["case_id"] + ".json.gz")
        if method == NET or "core_batch" in meta:
            data, digest = payload(path, arg[3], method, arg[4], arg[5], root.name == "morph")
            check(dict(data["row"], record_sha256=digest) == r, "evaluation row differs from trace")
        else:
            # Aggregate.add validates the full training payload before fitting.
            check(file_sha256(path) == r["record_sha256"], "trace changed")
    check(latency(seq) == idx["timing"], "changed timing evidence")
    return seq


def _seal_batch(folder, items, seq, *, recover=False):
    """Publish an index only for the exact, fully validated JSONL bytes."""
    method = items[0][2]
    cohort = [item[3] for item in items]
    audit.require_valid(audit.audit_rows(seq, [method], cohort, cfg=CFG), expected=len(cohort))
    data = b"".join(encode(r) + b"\n" for r in seq)
    path = folder / "flights.jsonl"
    if recover:
        check(path.read_bytes() == data, "interrupted batch rows differ from original records")
    else:
        atom(path, data)
    save(
        folder / "index.json",
        dict(
            binding=items[0][4],
            records=[receipt(r) for r in seq],
            flights_sha256=sha(data),
            timing=latency(seq),
        ),
    )


def _recover_batch(folder, items):
    """A published flights.jsonl is a complete batch, never a list of pending work."""
    records = folder / "records"
    expected = {item[3]["case_id"] + ".json.gz" for item in items}
    check(
        len(expected) == len(items) and {p.name for p in records.glob("*.json.gz")} == expected,
        "interrupted batch has missing or extra records",
    )
    seq = []
    for arm, _, method, case, binding, actor in items:
        path = records / (case["case_id"] + ".json.gz")
        data, digest = payload(path, case, method, binding, actor, arm == "morph")
        seq.append(dict(data["row"], record_sha256=digest))
    _seal_batch(folder, items, seq, recover=True)
    return seq


def _channel(key, paired):
    name, arm = key
    return f"{name}/{arm}" if paired else arm


def _recover_partial(items):
    """Before any new launch, authenticate every existing partial record."""
    folder = Path(items[0][1]) / "records"
    found = {p.name for p in folder.glob("*.json.gz")}
    rows, missing = {}, []
    for item in items:
        arm, _, method, case, binding, actor_hash = item
        key = case["case_id"]
        filename = key + ".json.gz"
        if filename not in found:
            missing.append(item)
            continue
        found.remove(filename)
        data, digest = payload(folder / filename, case, method, binding, actor_hash, arm == "morph")
        rows[key] = dict(data["row"], record_sha256=digest)
    check(not found, "extra records in partial batch")
    return rows, missing


def _abort(pool, pending):
    for future in pending:
        future.cancel()
    if hasattr(pool, "terminate_workers"):
        pool.terminate_workers()
    else:
        # Python 3.11 has no public method to stop a running ProcessPoolExecutor.
        for child in list((getattr(pool, "_processes", None) or {}).values()):
            if child.is_alive():
                child.terminate()


def _dispatch(root, workers, models, missing, rows, report):
    # Work order is fixed before observing outcomes. Each key is (batch, arm);
    # parent and candidate may intentionally have the same arm and case ID.
    tasks = (
        item
        for group in itertools.zip_longest(*missing.values())
        for item in group
        if item is not None
    )
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=init_worker,
        initargs=({key: models[key] for key in missing},),
    )
    pending = {}

    def submit():
        check_stop(root)
        item = next(tasks, None)
        if item is not None:
            pending[pool.submit(work, item)] = item

    try:
        for _ in range(workers):
            submit()
        tick = time.monotonic()
        while pending:
            finished, _ = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
            check_stop(root)
            # Surface failures before submitting replacements for completed work.
            for f in finished:
                original = pending.pop(f)
                folder = Path(original[1])
                try:
                    arm, row = f.result()
                    key = row["case_id"]
                    group = rows[folder.name, original[0]]
                    check(
                        arm == original[0]
                        and original[3]["case_id"] == key
                        and key not in group
                        and row["controller"].get("policy_sha256") == original[5],
                        "duplicate/wrong result or policy",
                    )
                except Exception:
                    # A killed worker cannot write its own error record.
                    if not (folder / "errors").exists():
                        save(
                            folder / "errors" / "pool.json",
                            dict(
                                time=utc(),
                                case=original[3]["case_id"],
                                binding=original[4],
                                job=os.getenv("SLURM_JOB_ID"),
                                traceback=traceback.format_exc(),
                            ),
                        )
                    raise
                group[key] = row
                if len(group) % 25 == 0 or len(group) <= 2:
                    report("running")
                    tick = time.monotonic()
            for _ in finished:
                submit()
            if time.monotonic() - tick >= 60:
                report("running")
                tick = time.monotonic()
    except BaseException:
        _abort(pool, pending)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _run_panels(root, meta, stage, method, cohort, panels):
    """One execution barrier for all channels, separate recovery and evidence for each."""
    check_stop(root)
    models = {(name, arm): m for name, panel in panels.items() for arm, m in panel.items()}
    check(models and cohort, "empty batch")
    paired = len(panels) > 1
    batches = {}
    for (name, arm), model in models.items():
        folder = root / arm / name
        if (
            (folder / "index.json").exists()
            or (folder / "flights.jsonl").exists()
            or any((folder / "records").glob("*.json.gz"))
        ):
            check((folder / "binding.json").is_file(), "missing batch binding")
        batches[name, arm] = prepare(root / arm, meta, name, method, cohort, model)

    ready, rows, missing = {}, {}, {}
    start = time.perf_counter()
    for key, items in batches.items():
        check_stop(root)
        name, arm = key
        folder = root / arm / name
        if (folder / "index.json").exists():
            ready[key] = read_rows(root / arm, name, method, cohort, meta, models[key])
        elif (folder / "flights.jsonl").exists():
            ready[key] = _recover_batch(folder, items)
        else:
            rows[key], todo = _recover_partial(items)
            if todo:
                missing[key] = todo
    recovery_seconds = time.perf_counter() - start
    from_cache = [_channel(key, paired) for key in models if key not in missing]

    def report(label):
        progress(
            root,
            label,
            batch=stage,
            stages={
                _channel(k, paired): dict(
                    returned=len(v),
                    expected=len(cohort),
                    remaining=len(cohort) - len(v),
                    hits_so_far=sum(r["hit"] for r in v.values()),
                    statuses=dict(Counter(r["failure_category"] for r in v.values())),
                )
                for k, v in rows.items()
            },
        )

    if missing:
        report("batch_start")
        _dispatch(root, meta["workers"], models, missing, rows, report)
    for key, collected in rows.items():
        check_stop(root)
        name, arm = key
        folder = root / arm / name
        seq = [collected[c["case_id"]] for c in cohort]
        check(
            {f.name for f in (folder / "records").glob("*.json.gz")}
            == {r["case_id"] + ".json.gz" for r in seq},
            "extra records",
        )
        _seal_batch(folder, batches[key], seq)
    if missing:
        report("batch_complete")
    start = time.perf_counter()
    for name, arm in rows:
        ready[name, arm] = read_rows(root / arm, name, method, cohort, meta, models[name, arm])
    progress(
        root,
        "batch_verified",
        batch=stage,
        from_cache=from_cache,
        verification_seconds=time.perf_counter() - start + recovery_seconds,
    )
    return {name: {arm: ready[name, arm] for arm in panel} for name, panel in panels.items()}


def run_batch(root, meta, name, method, cohort, models):
    return _run_panels(root, meta, name, method, cohort, {name: models})[name]


def run_gate_pair(root, meta, n, gate, parents, current):
    """Evaluate both roles on the entire fresh gate in one bounded worker pool."""
    check(
        type(n) is int and n >= 2 and parents and parents.keys() == current.keys(),
        "unpaired admission models or invalid generation",
    )
    check(
        set(parents) <= {"fixed", "morph"}
        and "diagnostic" not in meta
        and "head_panel" not in meta,
        "invalid admission arms or scope",
    )
    left, right = f"parent_v{n:02d}", f"candidate_v{n:02d}"
    panels = {left: parents, right: {arm: current[arm] for arm in parents}}
    result = _run_panels(root, meta, f"gate_v{n:02d}", NET, gate, panels)
    return result[left], result[right]
