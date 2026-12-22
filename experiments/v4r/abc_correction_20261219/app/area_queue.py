"""Share one bounded spawn pool across independent morphing curricula."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import zip_longest
import multiprocessing as mp
from pathlib import Path
import time
import traceback

from . import batches as b
from .contract import check


def _work(key, item):
    """A spawn worker runs one flight at a time. Scope the actor alias to that flight."""
    route, name = key
    arm, folder = item[:2]
    check(arm == "morph" and Path(folder).parts[-3:] == (route, arm, name), "wrong route")
    b.active[name, arm] = b.active[key]
    try:
        return b.work(item)
    finally:
        del b.active[name, arm]


def _dispatch(root, workers, models, pending, groups, progress):
    size = min(workers, len(pending))
    todo = iter(pending)
    pool = ProcessPoolExecutor(
        max_workers=size,
        mp_context=mp.get_context("spawn"),
        initializer=b.init_worker,
        initargs=(models,),
    )
    active = {}

    def fill():
        b.check_stop(root)
        job = next(todo, None)
        if job is not None:
            active[pool.submit(_work, *job)] = job

    try:
        for _ in range(size):
            fill()
        tick = time.monotonic()
        finished = 0
        while active:
            done, _ = wait(active, timeout=45, return_when=FIRST_COMPLETED)
            b.check_stop(root)
            for future in done:
                key, item = active.pop(future)
                cid = item[3]["case_id"]
                try:
                    arm, row = future.result()
                    check(
                        arm == item[0] and row["case_id"] == cid and cid not in groups[key]
                        and row["controller"].get("policy_sha256") == item[5],
                        "worker result or actor mismatch",
                    )
                    groups[key][cid] = row
                except BaseException:
                    b.save(
                        Path(item[1]) / "errors" / "dispatch.json",
                        dict(case=cid, binding=item[4], message=traceback.format_exc()),
                    )
                    raise
            for _ in done:
                fill()
            finished += len(done)
            if finished >= 20 or time.monotonic() - tick >= 45:
                progress("queue_running")
                tick, finished = time.monotonic(), 0
    except BaseException:
        b._abort(pool, active)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def run(root: Path, stage: str, panels: dict, verify=False):
    """Map (route, name) to ordered rows for each (meta, method, cases, model)."""
    b.check_stop(root)
    check(panels and type(verify) is bool, "invalid execution plan")
    workers = next(iter(panels.values()))[0]["workers"]
    check(type(workers) is int and 1 <= workers <= 96, "invalid worker count")
    ready, tasks, groups, waiting = {}, {}, {}, {}

    def read(key):
        route, name = key
        meta, method, cases, model = panels[key]
        return b.read_rows(root / route / "morph", name, method, cases, meta, model)

    for key, (meta, method, cases, model) in panels.items():
        route, name = key
        check(
            route in ("wide", "grow") and name and name == Path(name).name and name != ".."
            and meta["workers"] == workers and cases,
            "invalid route or panel",
        )
        folder = root / route / "morph" / name
        if verify or (folder / "index.json").exists():
            ready[key] = read(key)
            continue
        if (folder / "flights.jsonl").exists() or any((folder / "records").glob("*.json.gz")):
            check((folder / "binding.json").is_file(), "missing original binding")
        items = b.prepare(folder.parent, meta, name, method, cases, model)
        if (folder / "flights.jsonl").exists():
            ready[key] = b._recover_batch(folder, items)
            continue
        tasks[key] = items
        groups[key], todo = b._recover_partial(items)
        if todo:
            waiting[key] = [(key, item) for item in todo]
    if verify:
        return ready

    pending = [job for turn in zip_longest(*waiting.values()) for job in turn if job is not None]
    order = [(key, item[3]["case_id"]) for key, item in pending]
    check(len(order) == len(set(order)), "duplicate dispatch")
    total = sum(len(panel[2]) for panel in panels.values())
    plan = dict(total=total, reused=total - len(order), missing=len(order), sequence=b.content_hash(order))

    def progress(label):
        counts = {"/".join(k): len(ready[k] if k in ready else groups[k]) for k in panels}
        b.progress(root, label, batch=stage, initial=plan, returned=sum(counts.values()), counts=counts)

    progress("queue_start")
    if pending:
        models = {key: panels[key][3] for key in waiting}
        _dispatch(root, workers, models, pending, groups, progress)
    for key, returned in groups.items():
        b.check_stop(root)
        folder = root / key[0] / "morph" / key[1]
        rows = [returned[case["case_id"]] for case in panels[key][2]]
        check(
            len(rows) == len(returned)
            and {p.name for p in (folder / "records").glob("*.json.gz")}
            == {row["case_id"] + ".json.gz" for row in rows},
            "record set mismatch",
        )
        b._seal_batch(folder, tasks[key], rows)
        ready[key] = read(key)
    progress("queue_verified")
    return ready
