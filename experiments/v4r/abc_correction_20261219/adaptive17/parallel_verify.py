"""Read-only, bounded verification of sealed adaptive17 packets.

Workers only read immutable archives. The parent validates the full inventory,
original policy identity, report order and row digest using sequential_design.archive.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from multiprocessing import get_context
import os
from pathlib import Path
import zipfile

_POOL = None


def worker_count():
    raw = os.environ.get("ADAPTIVE17_VERIFY_WORKERS", "1")
    if raw not in tuple(map(str, range(1, 9))):
        raise ValueError("verify worker count must be 1..8")
    count = int(raw)
    if "SLURM_CPUS_PER_TASK" in os.environ and count > int(os.environ["SLURM_CPUS_PER_TASK"]):
        raise ValueError("too few verification CPUs in the allocation")
    if hasattr(os, "sched_getaffinity") and count > len(os.sched_getaffinity(0)):
        raise ValueError("verify worker count exceeds CPU affinity")
    return count


@contextmanager
def verification():
    """One reusable pool for all blocks and rounds. Nested center loads reuse it."""
    global _POOL
    if _POOL is not None or worker_count() == 1:
        yield
        return
    with ProcessPoolExecutor(worker_count(), mp_context=get_context("spawn")) as pool:
        _POOL = pool
        try:
            yield
        finally:
            _POOL = None


@lru_cache(maxsize=4)
def _policy(root, key):
    from .contract import c, pc, check
    import re
    check(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "invalid model hash")
    path = root / "models" / (key + ".json")
    check(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
          "model escaped verification root")
    model = pc.verify_policy(c.read(path), cfg=c.CFG)
    check(model["sha256"] == key and model["drag_model"] == c.teacher_model()
          and model["seed"] == c.SEED, "different archived policy")
    return model


def _block(task):
    from . import flights
    from .contract import c, check
    folder, name, key, jobs, collect, legacy = task
    raw = (folder / name).read_bytes()
    check(name[11:] == c.sha(raw) + ".zip", "changed verification block")
    policies = {h: _policy(folder.parent.parent, h) for h in {v[1] for v in jobs.values()} if h}
    result = {}
    flights.unpack(raw, key, jobs, result, collect, attested=True,
                   policies=policies, legacy_center=legacy)
    check(set(result) == set(jobs), "incomplete verified block")
    return name, result


def _tasks(folder, blocks, key, jobs, collect, legacy):
    seen = set()
    for i, name in enumerate(blocks):
        if not name.startswith(f"block{i:05d}_") or Path(name).name != name:
            raise ValueError("unexpected archive block name")
        path = folder / name
        if path.is_symlink() or path.resolve().parent != folder:
            raise ValueError("linked archive block")
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
        members = set(names)
        if (not names or len(members) != len(names) or seen & members
                or any(k not in jobs for k in members)):
            raise ValueError("duplicate or foreign archive record")
        seen.update(members)
        yield folder, name, key, {k: jobs[k] for k in names}, collect, legacy
    if seen != set(jobs):
        raise ValueError("incomplete archive inventory")


def read(folder, blocks, key, jobs, collect, policies, legacy):
    """Parallelize independent blocks only. No submission of flights or model fitting."""
    from . import flights
    result = {}
    if _POOL is None or len(blocks) < 2:
        for name in blocks:
            flights.unpack((folder/name).read_bytes(), key, jobs, result, collect,
                           attested=True, policies=policies, legacy_center=legacy)
        return result
    # Only hashes and per-block assignments cross the process boundary.
    # Bulk models are loaded once per worker from the checked experiment root.
    if set(policies) != {item[1] for item in jobs.values() if item[1]}:
        raise ValueError("different worker policy set")
    tasks = _tasks(folder.resolve(), blocks, key, jobs, collect, legacy)
    for name, (returned, fragment) in zip(blocks, _POOL.map(_block, tasks), strict=True):
        if name != returned or result.keys() & fragment.keys():
            raise ValueError("changed order or repeated record")
        result.update(fragment)
    if result.keys() != jobs.keys():
        raise ValueError("missing verified records")
    return result


def record_verified(root, arm, experiment, flights, receipt):
    # The training archive is sealed. Record successful replay in a sibling file only.
    from .contract import c, check, file_sha256, save
    from .run import hashes
    path = root / "complete.json"
    check(receipt == c.read(path) and receipt["experiment"] == experiment
          and receipt["flights"] == flights and receipt["files"] == hashes(root),
          "training archive changed during replay")
    sha = file_sha256(path)
    target = root.with_name(root.name + ".verified-" + sha + ".json")
    body = dict(schema="adaptive17/full-replay/1", arm=arm, experiment=experiment,
                flights=flights, completion_sha256=sha, status="CURRICULUM_VERIFIED")
    if target.exists():
        check(not target.is_symlink() and c.read(target) == body, "changed replay receipt")
    else:
        save(target, body)
    return target
