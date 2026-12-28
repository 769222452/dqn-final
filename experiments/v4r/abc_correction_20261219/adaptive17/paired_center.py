"""Independent center BC and sequential DAgger for the two paired OPEN arms.

Keep the legacy clone/collector schedule, not the legacy models.  Neither arm
imports flight outcomes from the other.  The center gate compares full flights
on new tasks, while the next collector is always the just-fitted candidate.
A rejected final candidate contributes its data ledger, never its weights.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import sys
import time
import traceback

from . import contract as t, flights, learn, open_initial, sequential_design as sd, space
from .arm import ARM, FIXED, MORPH, PAIRED
from .contract import ROOT, c, ca, check, digest, file_sha256, pc
from .return_checkpoint import carry
from .parallel_verify import verification
from .run import hashes
from .sequential import paired, update

LAST = 11
QUOTA = {"fit": 160, "hold": 32, "admit": 192}
BUDGET = 192 + LAST * (2 * 192 + 2 * 192)
REGISTRY_SIZE = (LAST + 1) * sum(QUOTA.values()) * 2
DESIGN = dict(schema="adaptive17/paired-center/1", training_seed=17, arm=ARM,
              fixed_geometry=c.LOCK if FIXED else None, quota=QUOTA, generations=LAST,
              pilot="g0 teacher BC; g1..g11 sequential, no pooled diagnostic",
              collector="previous candidate", weights="collector; frozen g0 normalization",
              validation="paired center gate g1..11, g0 admission reserved but unused",
              continuation="retain entire ledger and use incumbent weights after g11",
              initial_lift=open_initial.SPEC, flights=BUDGET, test_access=False)


def _root():
    return Path(os.environ["PAIRED_CENTER_ROOT"]).resolve()


def _cohorts():
    """Rebuild the historical seed-17 center task stream, without inspecting outcomes."""
    check(space.CENTER_ONLY and tuple(space.BOUNDS) == (2225, 2275, 1400, 1500)
          and space.SEED == 20261224011700 and t.START["fit"] == 48100000
          and t.START["hold"] == 48200000 and t.START["admit"] == 48300000,
          "wrong center sampler")
    state = space.initialize()
    panels, registry = [], set()
    for g in range(LAST + 1):
        parts = {}
        for split, n in QUOTA.items():
            focus = list(state["cells"]) if split == "admit" else None
            rows = t.cases(space.propose(state, g, n, split, focus=focus), g, split)
            check(len(rows) == n and Counter(x["cell"] for x in rows)
                  == dict.fromkeys(state["cells"], n // 4), "unbalanced center tasks")
            check(all(x["generation"] == g and x["split"] == x["case"]["split"] == split
                      and x["case"]["scenario"]["level"] == "L2"
                      and x["case"]["scenario"]["seed"] == t.START[split] + g * 5000 + i
                      and space.locate(*space._xy(x)) == x["cell"]
                      and (x["case"]["target"]["range_km"], x["case"]["target"]["speed_mps"])
                          == tuple(space._xy(x)) for i, x in enumerate(rows)),
                  "wrong center task, field or stratum")
            t.claim(rows, registry)
            parts[split] = rows
        if g:
            sd.admission(parts["admit"], g)
        panels.append(parts)
    check(len(registry) == REGISTRY_SIZE, "duplicate center fields or coordinates")
    return panels, registry


def _record(path, data, readonly):
    if readonly:
        check(path.is_file() and not path.is_symlink()
              and path.read_bytes() == c.encode(ca.json_value(data)), "changed center record " + str(path))
    else:
        t.save(path, data)


def _seal(root, *, create=False):
    check(PAIRED and ARM in ("fixed", "morph") and (MORPH == (ARM == "morph"))
          and (FIXED == (ARM == "fixed")) and os.environ.get("ADAPTIVE17_OPEN") == "1"
          and learn.SPEC["seed"] == c.SEED == 17, "wrong paired center profile")
    panels, registry = _cohorts()
    key = digest(panels)
    contract = t.identity(key, workers=t.WORKERS)
    body = ca.json_value(dict(design=DESIGN, panel_sha=key, environment=contract,
                             reference=open_initial.nominal_reference()))
    info = dict(body, id=digest(body))
    _record(root / "identity.json", info, not create)
    _record(root / "panels.json", panels, not create)
    return info, panels, registry


def _worker(aero):
    from . import fast_aero
    flights.init()
    fast_aero.install(ca.runtime(), morph=MORPH, expected=aero)
    open_initial.install()


def _model(root, key):
    check(isinstance(key, str) and len(key) == 64 and all(x in "0123456789abcdef" for x in key),
          "bad center model key")
    m = pc.verify_policy(c.read(root / "models" / (key + ".json")), cfg=c.CFG)
    check(m["sha256"] == key and m["fit_identity"]["arm"] == ARM
          and m["seed"] == 17 and m["drag_model"] == c.teacher_model(),
          "wrong center model identity")
    return m


def _fit(root, key, g, history, collector, packets, readonly):
    prior = collector["sha256"] if collector else None
    binding = digest(dict(experiment=key, generation=g, collector=prior, training=packets))
    path = root / "fits" / f"g{g:02d}.json"
    if readonly or path.exists():
        cached = c.read(path)
        d = cached["diagnostics"]
        check(cached["binding"] == binding and digest(d) == cached["digest"], "changed center fit")
        model = _model(root, d["policy"])
    else:
        started = time.monotonic()
        model, d = learn.fit(history, collector, g, key)
        check(flights.publish_model(model) == d["policy"], "center policy mismatch")
        t.save(path, dict(binding=binding, diagnostics=d, digest=digest(d),
                          seconds=time.monotonic() - started))
    meta = model["fit_identity"]
    check(meta == d["identity"] and meta["arm"] == ARM and meta["experiment"] == key
          and meta["generation"] == g and meta["parent"] == prior and len(meta["plan_data"]) == g + 1
          and meta["learn_sha256"] == digest(learn.SPEC) and meta["fit_seed"] == c.SEED
          and "return_learning" not in meta and not meta.get("pooled_diagnostic")
          and model["n_flights"] == len(history) == (g+1)*192, "wrong center fit lineage")
    if collector:
        old = collector["fit_identity"]
        check(meta["plan_data"][:-1] == old["plan_data"]
              and meta["scaler_sha256"] == old["scaler_sha256"]
              and all(d[h]["initialized_from"] == digest(collector[h+"_head"]) for h in learn.HEADS),
              "changed center training data, initial weights or scaler")
    return model, d


def _handoff(latest, incumbent):
    """A prior champion keeps its original weights but never erases later training visits."""
    check(latest["fit_identity"]["generation"] == LAST
          and latest["fit_identity"]["experiment"] == incumbent["fit_identity"]["experiment"]
          and latest["fit_identity"]["arm"] == incumbent["fit_identity"]["arm"] == ARM
          and 0 <= incumbent["fit_identity"]["generation"] <= LAST,
          "incompatible center handoff")
    chosen = latest if latest["sha256"] == incumbent["sha256"] else carry(latest, incumbent)
    check(chosen["fit_identity"] == latest["fit_identity"]
          and all(chosen[h+"_head"] == incumbent[h+"_head"] for h in learn.HEADS),
          "wrong inherited center weights or ledger")
    return chosen

def _study(root, info, panels, registry, *, pool=None):
    readonly = pool is None
    key = info["id"]
    completed = 0
    packets, visits, decisions, collectors = [], [], [], {}
    receipts = set()
    latest = incumbent = None

    def flight(tag, points, models, collect):
        nonlocal completed
        if readonly:
            rows = sd.archive(root, tag, key, points, models, collect)
        else:
            rows = flights.phase(pool, key, tag, points, models, collect)
        receipts.add(tag)
        check(set(rows) == set(models) and all(len(v) == len(points) for v in rows.values()),
              "incomplete center flight panel")
        completed += len(models) * len(points)
        return rows

    for g, parts in enumerate(panels):
        points = parts["fit"] + parts["hold"]
        actors = {"teacher": None}
        if g:
            actors["student"] = latest
            collectors[str(g)] = latest["sha256"]
        tag = f"g{g:02d}_collect"
        rows = flight(tag, points, actors, True)
        packets.append(file_sha256(root / "packets" / tag / "receipt.json"))
        visits.extend(dict(p, teacher=rows["teacher"][i],
                           student=rows["student"][i] if g else None) for i,p in enumerate(points))
        candidate, diag = _fit(root, key, g, visits, latest, packets, readonly)
        check(diag["collectors"] == collectors, "student collectors changed")
        if not g:
            incumbent = candidate
            initial = candidate["sha256"]
            gate = None
        else:
            gate = paired(parts["admit"], flight(f"g{g:02d}_admit", parts["admit"],
                          {"parent": incumbent, "candidate": candidate}, False), g)
        before = incumbent["sha256"] if g else None
        if g == LAST:
            # Validate every generation's real label receipts before the handoff.
            _, names, held, hashes_, counts, audit = learn._prepare(visits, latest, g)
            check(hashes_ == candidate["fit_identity"]["plan_data"] and names == candidate["fit_cases"]
                  and held == candidate["holdout_scenarios"] and audit["collectors"] == collectors
                  and ca.json_value(counts) == candidate["fit_counts"], "center label ledger changed")
        latest, incumbent = update(incumbent, candidate, gate) if g else (candidate, candidate)
        item = dict(generation=g, experiment=key, collector=collectors.get(str(g)),
                    champion_before=before, candidate=latest["sha256"], champion_after=incumbent["sha256"],
                    gate=gate, rollout={split:{name:t.metrics([x["row"] for x in group[a:b]])
                            for name,group in rows.items()}
                            for split,a,b in (("fit",0,160),("hold",160,192))})
        decisions.append(item)
        _record(root / "decisions" / f"g{g:02d}.json", item, readonly)
        if not readonly:
            print("CENTER_GATE", ARM, g, "BC" if not g else gate["accepted"],
                  item["rollout"]["fit"]["teacher"]["hits"],
                  "-" if not g else item["rollout"]["fit"]["student"]["hits"],
                  "-" if not g else gate["parent_metrics"]["hits"],
                  "-" if not g else gate["candidate_metrics"]["hits"],
                  [] if not g else gate["reasons"], flush=True)

    check(completed == BUDGET and len(receipts) == 2*LAST+1
          and receipts == {p.parent.name for p in (root/"packets").glob("*/receipt.json")}
          and len(visits) == 2304 and len(registry) == REGISTRY_SIZE, "wrong center inventory")
    chosen = _handoff(latest, incumbent)
    if not readonly:
        check(flights.publish_model(chosen) == chosen["sha256"], "center publish mismatch")
    check(chosen == _model(root, chosen["sha256"]), "center handoff changed")
    frozen = dict(experiment=key, arm=ARM, initial=initial, latest=latest["sha256"],
                  accepted=[x["generation"] for x in decisions[1:] if x["gate"]["accepted"]],
                  retained_generation=incumbent["fit_identity"]["generation"],
                  retained=incumbent["sha256"], start=chosen["sha256"], flights=completed,
                  panel_sha=info["panel_sha"], decisions=digest(decisions))
    _record(root / "history.json", decisions, readonly)
    _record(root / "frozen.json", frozen, readonly)
    return chosen, visits, registry


def _completion(root, info, *, verify_files):
    receipt = c.read(root / "complete.json")
    files = receipt["files"]
    check(receipt["arm"] == ARM and receipt["experiment"] == info["id"]
          and receipt["flights"] == BUDGET, "wrong center completion")
    for filename in ("identity.json", "panels.json", "frozen.json"):
        check(file_sha256(root/filename) == files[filename], "changed center seal " + filename)
    frozen = c.read(root / "frozen.json")
    check(frozen["arm"] == ARM and frozen["experiment"] == info["id"]
          and frozen["flights"] == BUDGET and frozen["panel_sha"] == info["panel_sha"]
          and frozen["start"] == receipt["start"], "wrong center selection")
    check(not verify_files or files == hashes(root), "changed center archive")
    return dict(source=info["id"], source_complete=file_sha256(root / "complete.json"),
                start=frozen["start"], arm=ARM)


def metadata():
    """Return the arm-specific source seal for the OPEN experiment identity."""
    root = _root()
    info, _, _ = _seal(root)
    return _completion(root, info, verify_files=False)


def load():
    """Read all evidence afresh. No fitting or simulation is dispatched by this path."""
    root = _root()
    info, panels, registry = _seal(root)
    meta = _completion(root, info, verify_files=True)
    with verification():
        result = _study(root, info, panels, registry)
    check(result[0]["sha256"] == meta["start"], "changed incoming weights")
    return result


def main(mode):
    root = _root()
    check(root == ROOT and mode in ("check", "run", "verify"), "wrong paired center directory or mode")
    if mode == "verify" or (mode == "run" and (root / "complete.json").exists()):
        model, _, _ = load()
        print("PAIRED_CENTER_VERIFIED", ARM, model["sha256"], BUDGET, flush=True)
        return
    info, panels, registry = _seal(root, create=mode=="check")
    if mode == "check":
        print("PAIRED_CENTER_READY", ARM, info["id"], info["panel_sha"], BUDGET, flush=True)
        return
    n = t.WORKERS
    check(os.environ.get("SLURM_CPUS_PER_TASK") == str(n) and len(os.sched_getaffinity(0)) >= n
          and not (root / "STOP").exists(), "wrong center allocation or stop requested")
    job = os.environ["SLURM_JOB_ID"]
    t.save(root / "jobs" / (job + ".json"), dict(job=job, experiment=info["id"], arm=ARM,
                                                 affinity=sorted(os.sched_getaffinity(0))))
    with ProcessPoolExecutor(n, mp_context=get_context("spawn"), initializer=_worker,
                             initargs=(info["environment"]["paired_aero"],)) as pool:
        model, _, _ = _study(root, info, panels, registry, pool=pool)
    # Do not publish a success marker until replay has checked every raw flight and decision.
    with verification():
        verified, _, _ = _study(root, info, panels, registry)
    check(verified == model, "center replay mismatch")
    t.save(root/"complete.json", dict(experiment=info["id"], job=job, arm=ARM,
                                      flights=BUDGET, start=model["sha256"], files=hashes(root)))
    print("PAIRED_CENTER_VERIFIED", ARM, model["sha256"], BUDGET, flush=True)


if __name__ == "__main__":
    import fcntl
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main(sys.argv[1])
        except BaseException:
            if sys.argv[1] == "run" and not (ROOT/"complete.json").exists():
                c.atom(ROOT/"errors"/f"stop_{time.time_ns()}.log", traceback.format_exc().encode())
            raise
