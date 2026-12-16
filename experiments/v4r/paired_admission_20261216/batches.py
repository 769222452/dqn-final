"""One collection or evaluation batch. Per-flight atomic records and binding checks."""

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
from target_rl.v4r import paired_evidence as audit
from target_rl.v4r import policy_control as pc

from .actors import fly, validate_record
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
            active[k] = pc.verify_policy(m, cfg=CFG) if m else None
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
        policy = active[arm]
        check((None if policy is None else policy["sha256"]) == actor_hash, "worker policy mismatch")
        if not path.exists():
            if policy and "head_pair" in policy:
                from .head_panel import DiagnosticStudent

                check(method == NET and morph, "head pair outside a diagnostic")
                d = fly(case, method, policy, morph, student=DiagnosticStudent)
            else:
                d = fly(case, method, policy, morph)
            if policy and "head_pair" in policy:
                d["row"]["controller"]["diagnostic_case_sha256"] = content_hash(case)
            d.update(batch=binding, case_sha256=content_hash(case))
            validate_record(d, case, method, actor_hash, morph)
            atom(
                path,
                gzip.compress(encode(dict(data=d, sha256=sha(encode(d)))), compresslevel=3, mtime=0),
            )
        d, h = payload(path, case, method, binding, actor_hash, morph)
        row = d["row"]
        row["record_sha256"] = h
        return arm, row
    except BaseException:
        save(
            folder / "errors" / (key + ".json"),
            dict(time=utc(), case=key, job=os.getenv("SLURM_JOB_ID"), traceback=traceback.format_exc()),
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


def expected_digest(meta, name, method):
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
    check(arm in ("fixed", "morph") and ((policy is None) == (name == "round_00")), "bad batch role")
    morph = arm == "morph"
    folder = root / name
    check(not (folder / "errors").exists(), "prior error")
    if "head_panel" not in meta and policy is not None:
        check("head_pair" not in policy, "diagnostic model in a regular batch")
    expected_n = meta["diagnostic"]["batch_size"] if "diagnostic" in meta else 800
    check(
        len(cohort) == expected_n and content_hash(cohort) == expected_digest(meta, name, method),
        "unregistered cohort or different experiment split",
    )
    audit.validate_manifest(cohort, [method])
    seeds = {c["scenario"]["seed"] for c in cohort}

    def disjoint(actor):
        check(seeds.isdisjoint(int(k.rsplit("_", 2)[1]) for k in actor["fit_cases"]), "fit overlap")

    disjoint(teacher_model())
    if "head_panel" in meta:
        from .head_panel import verify_pair

        check(method == NET and morph and policy is not None, "head panel is evaluation-only")
        verify_pair(policy)
        check(policy["sha256"] == meta["head_panel"][name], "wrong head combination")
        for source in policy["head_pair"]:
            disjoint(source)
    elif policy is not None:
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
        audit.strict_json(l) for l in (folder / "flights.jsonl").read_text(encoding="utf8").splitlines()
    ]
    check([receipt(r) for r in seq] == idx["records"] and len(seq) == len(cohort), "rows versus index")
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
        if method == NET:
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
        len(expected) == len(items)
        and {p.name for p in records.glob("*.json.gz")} == expected,
        "interrupted batch has missing or extra records",
    )
    seq = []
    for arm, _, method, case, binding, actor in items:
        path = records / (case["case_id"] + ".json.gz")
        data, digest = payload(path, case, method, binding, actor, arm == "morph")
        seq.append(dict(data["row"], record_sha256=digest))
    _seal_batch(folder, items, seq, recover=True)
    return seq


def run_batch(root, meta, name, method, cohort, models):
    check_stop(root)
    for arm in models:
        folder = root / arm / name
        if (folder / "index.json").exists() or (folder / "flights.jsonl").exists():
            check((folder / "binding.json").is_file(), "missing batch binding")
    batches = {k: prepare(root / k, meta, name, method, cohort, m) for k, m in models.items()}
    pending_batches, recovered = {}, {}
    recovery_start = time.perf_counter()
    for arm, items in batches.items():
        folder = root / arm / name
        if (folder / "index.json").exists():
            continue
        if (folder / "flights.jsonl").exists():
            recovered[arm] = _recover_batch(folder, items)
        else:
            pending_batches[arm] = items
    recovery_seconds = time.perf_counter() - recovery_start if recovered else 0.0
    if pending_batches:
        rows = {k: {} for k in pending_batches}

        def report(label):
            progress(
                root,
                label,
                batch=name,
                stages={
                    k: dict(
                        returned=len(v),
                        expected=len(cohort),
                        remaining=len(cohort) - len(v),
                        hits_so_far=sum(r["hit"] for r in v.values()),
                        statuses=dict(Counter(r["failure_category"] for r in v.values())),
                    )
                    for k, v in rows.items()
                },
            )

        report("batch_start")
        tasks = itertools.chain.from_iterable(zip(*pending_batches.values(), strict=True))
        pool = ProcessPoolExecutor(
            max_workers=meta["workers"],
            mp_context=mp.get_context("spawn"),
            initializer=init_worker,
            initargs=({k: models[k] for k in pending_batches},),
        )
        pending = {}

        def submit():
            check_stop(root)
            item = next(tasks, None)
            if item:
                pending[pool.submit(work, item)] = item

        try:
            for _ in range(meta["workers"]):
                submit()
            tick = time.monotonic()
            while pending:
                finished, _ = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
                check_stop(root)
                for f in finished:
                    original = pending.pop(f)
                    arm, row = f.result()
                    key = row["case_id"]
                    check(
                        arm == original[0] and original[3]["case_id"] == key and key not in rows[arm],
                        "duplicate/wrong result",
                    )
                    rows[arm][key] = row
                    if len(rows[arm]) % 25 == 0 or len(rows[arm]) <= 2:
                        report("running")
                        tick = time.monotonic()
                    submit()
                if time.monotonic() - tick >= 60:
                    report("running")
                    tick = time.monotonic()
        except BaseException:
            for f in pending:
                f.cancel()
            for child in list(pool._processes.values()):
                if child.is_alive():
                    child.terminate()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        for arm, items in pending_batches.items():
            folder = root / arm / name
            seq = [rows[arm][c["case_id"]] for c in cohort]
            check(
                {f.name for f in (folder / "records").glob("*.json.gz")}
                == {r["case_id"] + ".json.gz" for r in seq},
                "extra records",
            )
            _seal_batch(folder, items, seq)
        report("batch_complete")
    start = time.perf_counter()
    result = {
        k: recovered[k] if k in recovered else read_rows(root / k, name, method, cohort, meta, m)
        for k, m in models.items()
    }
    progress(
        root,
        "batch_verified",
        batch=name,
        from_cache=[k for k in models if k not in pending_batches],
        verification_seconds=time.perf_counter() - start + recovery_seconds,
    )
    return result
