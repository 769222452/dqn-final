"""Policy lineage uses fresh, full paired evidence."""

from pathlib import Path
import time

from target_rl.plan_identity import (
    _store_initialization_lock,
    content_hash,
    file_sha256,
)
from . import dual, dynamic, balanced

from .admission import compare
from .batches import check_stop, progress, run_batch, save
from .contract import LABEL, RULES, P, check, identity, read, runtime
from .diagnostics import persistence
from .fitting import Aggregate, choose, decision, dname, metrics, model_path, rname, NoNovelLabels
from .weighting import would_repeat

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
    check(
        1 <= parent_generation < n and type(comparison["accepted"]) is bool, "incomplete admission"
    )
    if not guarded:
        return n, "LATEST_CONTROL"
    return (n, "ACCEPT") if comparison["accepted"] else (parent_generation, "RETAIN_PARENT")


def admit(root, meta, n, current, parents, selected, gate, gate_rows):
    check((n > 1) == (gate_rows is not None), "gate stage mismatch")
    if n > 1:
        a, b = f"parent_v{n:02d}", f"candidate_v{n:02d}"
        left, right = gate_rows
        check(left.keys() == right.keys() == current.keys(), "incomplete gate arms")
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
    model = dual.verify(read(path))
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


FINAL = ("SMOKE_COMPLETE", "EMPIRICALLY_STABLE", "MAX_GENERATIONS_REACHED", "NO_NEW_COLLECTION")


def stopping(history, model, collections, design):
    """A data-exhaustion stop is independent of the convergence rule."""
    status = decision(history)
    if (
        design["manifest"]["plan"].get("profile") == "smoke"
        and len(history) == design["manifest"]["rounds"]
    ):
        return dict(status, status="SMOKE_COMPLETE", convergence_status=status["status"])
    if status["status"] in FINAL:
        return status
    panels = design["manifest"]["train"]
    next_panel = panels[0 if len(panels) == 1 else len(history)]["cases_sha256"]
    if would_repeat(collections, model, next_panel):
        return dict(
            status,
            convergence_status=status["status"],
            status="NO_NEW_COLLECTION",
            reason="same policy behavior and full task list already collected",
        )
    return status


def exhausted_selection(d, meta, n, previous, collector, ledger):
    """Seal a final collection with zero new labels. It is not a generation."""
    check(
        n > 1
        and previous["generation"] == n - 1
        and previous["test_used"] is False
        and previous.get("latest", previous["current"])["sha256"] == collector["sha256"]
        and ledger["new_fit_labels"] == 0
        and not model_path(d, n).exists()
        and not (d / f"generation_{n:02d}.json").exists(),
        "invalid terminal collection",
    )
    folder = d / rname(n - 1)
    check(read(folder / "effective_weights.json") == ledger, "unverified terminal weighting")
    receipt = dict(
        experiment=meta["id"],
        arm=d.name,
        round=n - 1,
        collector=collector["sha256"],
        weights=content_hash(ledger),
        index=file_sha256(folder / "index.json"),
        status="NO_NOVEL_LABELS",
        test_used=False,
    )
    return dict(previous, stop=receipt["status"], terminal_collection=receipt)


def run(root, meta, design):
    """Reconstruct ancestry from immutable records even after an interrupted comparison."""
    check_stop(root)
    check(not list(root.rglob("errors")), "existing unreviewed worker failure")
    mixed = meta["variant"] == balanced.VARIANT
    arms = tuple(meta["design"]["plan"]["roles"]) if mixed else ARMS
    check(
        meta["variant"] in ("anchored", "fresh", "balanced"), "historical diagnostic cannot train"
    )
    histories = {arm: [] for arm in arms}
    development = {arm: [] for arm in arms}
    agg = {arm: Aggregate(arm == "morph", meta, design["holdout"]) for arm in arms}
    parents = dict.fromkeys(arms)
    previous = parents.copy()
    selected = parents.copy()
    selections = {}
    refresh = RULES["variants"][meta["variant"]]["refresh"]
    for i in range(design["manifest"]["rounds"]):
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
        collectors = balanced.collection(n, previous, parents, meta["variant"])
        for arm, parent in collectors.items():
            check(
                not would_repeat(agg[arm].history, parent, content_hash(train)),
                "repeated collection blocked",
            )
        visits = run_batch(root, meta, rname(i), LABEL, train, collectors)
        current, counts = {}, {}
        for arm in parents:
            check_stop(root)
            progress(
                root,
                "fit_start",
                arm=arm,
                generation=n,
                collector=(i or None) if mixed else selected[arm],
            )
            started = time.monotonic()
            agg[arm].add(root / arm, i, visits[arm], train, collectors[arm])
            try:
                current[arm], counts[arm] = agg[arm].fit(root / arm, n)
            except NoNovelLabels:
                if not i:
                    raise  # There is no trained parent to retain on an empty R0.
                d = root / arm
                selections[arm] = exhausted_selection(
                    d, meta, n, selections[arm], collectors[arm], agg[arm].weighting
                )
                save(d / "no_novel_labels.json", selections[arm])
                progress(root, "NO_NOVEL_LABELS", round=i, arm=arm)
                continue
            progress(
                root,
                "fit_end",
                arm=arm,
                generation=n,
                aggregate_and_fit_s=time.monotonic() - started,
                effective_new=agg[arm].weighting["new_fit_labels"],
            )
        if not current:
            return selections
        parents = {arm: parents[arm] for arm in current}
        progress(
            root, "fit_complete", generation=n, models={k: v["sha256"] for k, v in current.items()}
        )
        # One shared queue. Only admission scores may affect the active parent.
        gate = design["gate"][i - 1] if i else None
        dev, gate_rows = dynamic.evaluate(root, meta, n, design["dev"], gate, parents, current)
        decisions = admit(root, meta, n, current, parents, selected, gate, gate_rows)
        progress(
            root,
            "admission_complete",
            generation=n,
            decisions={k: v["action"] for k, v in decisions.items()},
        )
        active = {}
        for arm, model in current.items():
            check_stop(root)
            d = root / arm
            note = decisions[arm]
            rec = metrics(
                d,
                agg[arm],
                i,
                collectors[arm],
                previous[arm],
                model,
                counts[arm],
                visits[arm],
                dev[arm],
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
            from .stratify import scores

            nfit = meta["design"]["plan"].get("fitted_cases", 600)
            if mixed:
                scores = balanced.scores
                if 'bands' in design:
                    from functools import partial
                    from .l2_report import stratified
                    scores = partial(stratified, bands=design['bands'])
                rec.update(
                    collector_generation=i or None,
                    admission_parent=note["parent_sha256"],
                    latest_candidate=model["sha256"],
                    admitted_policy=note["next_sha256"],
                )

            save(
                d / f"abc_v{n:02d}.json",
                dict(
                    experiment=meta["id"],
                    generation=n,
                    arm=arm,
                    model=model["sha256"],
                    development=scores(dev[arm], design["dev"]),
                    collection_fit=scores(visits[arm][:nfit], train[:nfit]),
                    collection_holdout=scores(visits[arm][nfit:], train[nfit:])
                    if len(train) > nfit
                    else None,
                ),
            )
            save(d / f"generation_{n:02d}.json", rec)
            hist = histories[arm]
            hist.append(rec)
            development[arm].append(dev[arm])
            save(d / f"diagnostic_{n:02d}.json", persistence(development[arm], design["dev"]))
            # Do not count repeated evaluations of a retained parent as stable candidates.
            selected[arm] = note["next_generation"]
            selected_model = model if selected[arm] == n else parents[arm]
            stop = stopping(hist, model if mixed else selected_model, agg[arm].history, design)
            save(d / f"convergence_{n:02d}.json", stop)
            check(selected_model["sha256"] == note["next_sha256"], "lineage mismatch")
            best = choose(hist)["generation"]
            selections[arm] = dict(
                current=model_pointer(d, hist, selected[arm]),
                best_development=model_pointer(d, hist, best),
                generation=n,
                stop=stop["status"],
                test_used=False,
            )
            if mixed:
                selections[arm]["latest"] = model_pointer(d, hist, n)
                selections[arm]["profile"] = meta["design"]["plan"]["profile"]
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
            if stop["status"] not in FINAL:
                active[arm] = selected_model
        parents = active
        if not parents:
            return selections
    raise RuntimeError("incomplete stopping state")


def execute(root, meta, design):
    from .cohorts import check_disjoint
    from .report import finalize

    if meta["variant"] == balanced.VARIANT:
        from .balanced_report import finalize
        if 'bands' in design:
            from .l2_report import finalize

    root = Path(root).resolve()
    check(meta["source"]["source_clean"], "tracked source changes")
    check(
        identity(
            meta["seed"],
            meta["variant"],
            meta["workers"],
            design["manifest"],
            meta["correction_mode"],
        )
        == meta,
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
            identity(
                meta["seed"],
                meta["variant"],
                meta["workers"],
                design["manifest"],
                meta["correction_mode"],
            )
            == meta,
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
