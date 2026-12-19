"""One bounded queue for verified independent flight batches."""

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from itertools import zip_longest
from pathlib import Path
import multiprocessing as mp
import time, traceback
from . import batches as b
from .contract import check


def mixed(root, meta, stage, panels, priority=(), expected=None, dry=False):
    """Mapping name -> (cases, arm->model). Stage and case bindings remain separate."""
    b.check_stop(root)
    check(panels and 1 <= meta["workers"] <= 44, "invalid execution plan")
    tasks = {}
    actors = {}
    groups = {}
    waiting = {}
    ready = {}
    for name, (cases, models) in panels.items():
        check(cases and models, "empty panel")
        for arm, model in models.items():
            key = (name, arm)
            folder = root / arm / name
            if (
                (folder / "index.json").exists()
                or (folder / "flights.jsonl").exists()
                or any((folder / "records").glob("*.json.gz"))
            ):
                check((folder / "binding.json").is_file(), "missing original binding")
            items = b.prepare(root / arm, meta, name, b.NET, cases, model)
            tasks[key] = items
            actors[key] = model
            if (folder / "index.json").exists():
                ready[key] = b.read_rows(root / arm, name, b.NET, cases, meta, model)
            elif (folder / "flights.jsonl").exists():
                ready[key] = b._recover_batch(folder, items)
            else:
                groups[key], todo = b._recover_partial(items)
                if todo:
                    waiting[key] = todo
    order = {cid: i for i, cid in enumerate(priority)}
    pending = [x for group in zip_longest(*waiting.values()) for x in group if x is not None]
    pending.sort(key=lambda x: order.get(x[3]["case_id"], len(order)))
    count = sum(map(len, tasks.values()))
    check(len({(x[0], x[1], x[3]["case_id"]) for x in pending}) == len(pending), "duplicate dispatch")
    plan = dict(
        total=count,
        reused=count - len(pending),
        missing=len(pending),
        sequence=b.content_hash([(Path(x[1]).name, x[0], x[3]["case_id"]) for x in pending]),
    )
    if expected is not None:
        check(plan == expected, "queue changed after preflight")
    if dry:
        return plan

    def progress(label):
        counts = {
            name + "/" + arm: len(ready[k] if k in ready else groups[k])
            for k in tasks
            for name, arm in [k]
        }
        b.progress(root, label, batch=stage, initial=plan, returned=sum(counts.values()), counts=counts)

    progress("queue_start")
    if pending:
        todo = iter(pending)
        pool = ProcessPoolExecutor(
            max_workers=min(meta["workers"], len(pending)),
            mp_context=mp.get_context("spawn"),
            initializer=b.init_worker,
            initargs=({k: actors[k] for k in waiting},),
        )
        active = {}

        def fill():
            b.check_stop(root)
            item = next(todo, None)
            if item is not None:
                active[pool.submit(b.work, item)] = item

        try:
            for _ in range(min(meta["workers"], len(pending))):
                fill()
            tick = time.monotonic()
            finished = 0
            while active:
                done, _ = wait(active, timeout=45, return_when=FIRST_COMPLETED)
                b.check_stop(root)
                for f in done:
                    item = active.pop(f)
                    folder = Path(item[1])
                    try:
                        arm, row = f.result()
                        cid = item[3]["case_id"]
                        target = groups[folder.name, item[0]]
                        check(
                            arm == item[0]
                            and row["case_id"] == cid
                            and cid not in target
                            and row["controller"]["policy_sha256"] == item[5],
                            "worker mismatch",
                        )
                        target[cid] = row
                    except BaseException:
                        b.save(
                            folder / "errors" / "dispatch.json",
                            dict(case=item[3]["case_id"], message=traceback.format_exc()),
                        )
                        raise
                for _ in done:
                    fill()
                finished += len(done)
                if finished >= 20 or time.monotonic() - tick >= 45:
                    progress("queue_running")
                    tick = time.monotonic()
                    finished = 0
        except BaseException:
            b._abort(pool, active)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    for (name, arm), returned in groups.items():
        b.check_stop(root)
        cases = panels[name][0]
        rows = [returned[c["case_id"]] for c in cases]
        folder = root / arm / name
        check(
            len(rows) == len(returned)
            and {x.name for x in (folder / "records").glob("*.json.gz")}
            == {r["case_id"] + ".json.gz" for r in rows},
            "record set mismatch",
        )
        b._seal_batch(folder, tasks[name, arm], rows)
        ready[name, arm] = b.read_rows(root / arm, name, b.NET, cases, meta, actors[name, arm])
    progress("queue_verified")
    return {name: {arm: ready[name, arm] for arm in models} for name, (_, models) in panels.items()}


def evaluate(root, meta, n, dev, gate, parents, current):
    check(
        type(n) is int
        and n >= 1
        and current
        and parents.keys() == current.keys()
        and set(current) <= {"fixed", "morph"}
        and "diagnostic" not in meta
        and "head_panel" not in meta,
        "unpaired arms",
    )
    check(
        (n == 1) == (gate is None) and all((old is None) == (n == 1) for old in parents.values()),
        "wrong gate or parent",
    )
    if n > 1:
        check(
            {x["scenario_id"] for x in dev}.isdisjoint(x["scenario_id"] for x in gate),
            "development and gate must have disjoint disturbances",
        )
    name = f"development_v{n:02d}"
    tasks = {name: (dev, current)}
    if n > 1:
        left, right = f"parent_v{n:02d}", f"candidate_v{n:02d}"
        tasks[left] = (gate, parents)
        tasks[right] = (gate, current)
    scores = mixed(root, meta, f"evaluation_v{n:02d}", tasks)
    return scores[name], ((scores[left], scores[right]) if n > 1 else None)
