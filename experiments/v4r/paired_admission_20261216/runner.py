"""Policy lineage uses fresh, full paired evidence."""

from pathlib import Path

from target_rl.plan_identity import (
    _store_initialization_lock,
    content_hash,
    file_sha256,
)
from target_rl.v4r import policy_control as pc

from .admission import compare
from .batches import check_stop, progress, run_batch, save
from .contract import CFG, LABEL, NET, RULES, P, check, identity, read, runtime
from .diagnostics import persistence
from .fitting import Aggregate, choose, decision, dname, metrics, model_path, rname

ARMS = ("fixed", "morph")


def adjusted_rule():
    rule = RULES["admission"].copy()
    rule["confidence"] = 1 - (1 - rule["confidence"]) / (P["maximum_generations"] - 1)
    return rule


def transition(n, variant, parent_generation, comparison):
    guarded = RULES["variants"][variant]["guard"]
    if n == 1:
        check(parent_generation is None and comparison is None, "unexpected bootstrap parent")
        return 1, "INITIAL_STUDENT"
    check(1 <= parent_generation < n and type(comparison["accepted"]) is bool, "incomplete admission")
    if not guarded:
        return n, "LATEST_CONTROL"
    return (n, "ACCEPT") if comparison["accepted"] else (parent_generation, "RETAIN_PARENT")


def admit(root, meta, n, current, parents, selected, gate):
    if n > 1:
        a, b = f"parent_v{n:02d}", f"candidate_v{n:02d}"
        left = run_batch(root, meta, a, NET, gate, parents)
        right = run_batch(root, meta, b, NET, gate, current)
    receipts = {}
    for arm, student in current.items():
        d = root / arm
        score = evidence = None
        if n > 1:
            score = compare(left[arm], right[arm], gate, rule=adjusted_rule())
            evidence = dict(
                cases=content_hash(gate),
                parent_batch=file_sha256(d / a / "index.json"),
                candidate_batch=file_sha256(d / b / "index.json"),
            )
        next_id, action = transition(n, meta["variant"], selected[arm], score)
        parent = parents[arm]
        record = dict(
            generation=n,
            arm=arm,
            experiment=meta["id"],
            parent_generation=selected[arm],
            parent_sha256=parent["sha256"] if parent else None,
            candidate_sha256=student["sha256"],
            score=score,
            evidence=evidence,
            action=action,
            next_generation=next_id,
            next_sha256=(student if next_id == n else parent)["sha256"],
        )
        save(d / f"admission_{n:02d}.json", record)
        receipts[arm] = record
    return receipts


def model_pointer(d, hist, n):
    info = hist[n - 1]
    path = model_path(d, n)
    model = pc.verify_policy(read(path), cfg=CFG)
    check(
        info["file_sha256"] == file_sha256(path) and info["model_sha256"] == model["sha256"],
        "checkpoint changed",
    )
    return dict(
        generation=n,
        sha256=info["model_sha256"],
        file=path.name,
        file_sha256=info["file_sha256"],
        development_hits=info["development_hits"],
        development_mean_G=info["development_mean_G"],
    )


def run(root, meta, design):
    """Reconstruct ancestry from immutable records even after an interrupted comparison."""
    check_stop(root)
    check(not list(root.rglob("errors")), "existing unreviewed worker failure")
    histories = {arm: [] for arm in ARMS}
    development = {arm: [] for arm in ARMS}
    agg = {arm: Aggregate(arm == "morph", meta, design["holdout"]) for arm in ARMS}
    parents = dict.fromkeys(ARMS)
    previous = parents.copy()
    selected = parents.copy()
    selections = {}
    refresh = RULES["variants"][meta["variant"]]["refresh"]
    for i in range(P["maximum_generations"]):
        n = i + 1
        check_stop(root)
        train = design["train"][i if refresh else 0]
        for arm in parents:
            if (root / arm / f"generation_{n:02d}.json").exists():
                check(
                    (root / arm / f"admission_{n:02d}.json").is_file()
                    and (root / arm / dname(n) / "index.json").is_file(),
                    "missing evidence for closed generation",
                )
            if model_path(root / arm, n).exists():
                check(
                    (root / arm / rname(i) / "index.json").is_file(),
                    "missing collection for saved model",
                )
            if (root / arm / f"admission_{n:02d}.json").exists():
                check(model_path(root / arm, n).is_file(), "missing model for existing decision")
                if n > 1:
                    for stage in ("parent", "candidate"):
                        check(
                            (root / arm / f"{stage}_v{n:02d}" / "index.json").is_file(),
                            "missing evidence for existing admission",
                        )
        visits = run_batch(root, meta, rname(i), LABEL, train, parents)
        current, counts = {}, {}
        for arm in parents:
            check_stop(root)
            progress(root, "fit_start", arm=arm, generation=n, collector=selected[arm])
            agg[arm].add(root / arm, i, visits[arm], train)
            current[arm], counts[arm] = agg[arm].fit(root / arm, n)
        # Development outcomes are not an input to the decision.
        decisions = admit(
            root, meta, n, current, parents, selected, design["gate"][i - 1] if i else None
        )
        dev = run_batch(root, meta, dname(n), NET, design["dev"], current)
        active = {}
        for arm, model in current.items():
            check_stop(root)
            d = root / arm
            note = decisions[arm]
            rec = metrics(
                d, agg[arm], i, parents[arm], previous[arm], model, counts[arm], visits[arm], dev[arm]
            )
            rec["gate_worker_seconds"] = (
                sum(
                    read(d / f"{stage}_v{n:02d}" / "index.json")["timing"]["worker_seconds"]
                    for stage in ("parent", "candidate")
                )
                if i
                else 0.0
            )
            rec.update(
                admission_sha256=content_hash(note),
                decision=note["action"],
                next_generation=note["next_generation"],
            )
            save(d / f"generation_{n:02d}.json", rec)
            hist = histories[arm]
            hist.append(rec)
            development[arm].append(dev[arm])
            save(d / f"diagnostic_{n:02d}.json", persistence(development[arm], design["dev"]))
            # Do not count repeated evaluations of a retained parent as stable candidates.
            stop = decision(hist)
            save(d / f"convergence_{n:02d}.json", stop)
            selected[arm] = note["next_generation"]
            selected_model = model if selected[arm] == n else parents[arm]
            check(selected_model["sha256"] == note["next_sha256"], "lineage mismatch")
            best = choose(hist)["generation"]
            selections[arm] = dict(
                current=model_pointer(d, hist, selected[arm]),
                best_development=model_pointer(d, hist, best),
                generation=n,
                stop=stop["status"],
                test_used=False,
            )
            save(d / f"selection_{n:02d}.json", selections[arm])
            previous[arm] = model
            progress(
                root,
                "generation_complete",
                arm=arm,
                generation=n,
                dev_hits=rec["development_hits"],
                accepted_parent=selected[arm],
                decision=note["action"],
                best_dev=best,
                convergence=stop["status"],
            )
            if stop["status"] not in ("EMPIRICALLY_STABLE", "MAX_GENERATIONS_REACHED"):
                active[arm] = selected_model
        parents = active
        if not parents:
            return selections
    raise RuntimeError("incomplete stopping state")


def execute(root, meta, design):
    from .cohorts import check_disjoint
    from .report import finalize

    root = Path(root).resolve()
    check(meta["source"]["source_clean"], "tracked source changes")
    check(
        identity(meta["seed"], meta["variant"], meta["workers"], design["manifest"]) == meta,
        "stale or foreign run identity",
    )
    check(
        meta["design"] == design["manifest"]
        and meta["id"] == content_hash({k: v for k, v in meta.items() if k != "id"}),
        "run identity mismatch",
    )
    check_disjoint([design])
    with _store_initialization_lock(root):
        if root.exists() and any(root.iterdir()):
            check((root / "identity.json").is_file(), "unbound result directory")
            check(not (root / "prepared.json").exists(), "use a separate directory for a run")
        save(root / "identity.json", meta)
        check_stop(root)
        check(not (root / "done.json").exists(), "completed output")
        save(root / "cohorts.json", design)
        runtime()
        progress(root, "initializing", experiment=meta["id"], workers=meta["workers"])
        selected = run(root, meta, design)
        progress(root, "verifying_evidence")
        flights = finalize(root, meta, design, selected)
        check(
            identity(meta["seed"], meta["variant"], meta["workers"], design["manifest"]) == meta,
            "experiment changed during execution",
        )
        files = {
            p.relative_to(root).as_posix(): file_sha256(p)
            for p in root.rglob("*")
            if p.is_file()
            and "records" not in p.parts
            and p.name not in ("done.json", "events.jsonl", "progress.json")
        }
        save(
            root / "done.json",
            dict(
                status="COMPLETE",
                experiment=meta["id"],
                files=files,
                selected=selected,
                flights=flights,
                test_used=False,
            ),
        )
        progress(root, "COMPLETE", selected=selected)
