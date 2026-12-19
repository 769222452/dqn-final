"""Full paired development evaluation for an internally screened correction candidate."""

import argparse
import os
from pathlib import Path
import launch  # noqa: F401  (bootstrap the pinned source and runtime)
from app import batches as b, cohorts, contract as c, dual, head_panel as h
from app.dynamic import mixed
from run_repair import HERE, PANEL, SOURCE, PRIORITY


def bind(workers, path):
    model = dual.verify(c.read(path))
    c.check(
        dual.is_dual(model) and dual.primary(model)["sha256"] == h.MODELS["abc1"],
        "candidate must use the archived ABC first generation",
    )
    panel = h.panels(h.reference_models(HERE / "evidence"))
    c.check(
        c.content_hash(panel) == PANEL and panel == c.read(HERE / "validation/cross/panel.json"),
        "development panel changed",
    )
    identity = c.identity(17, "guarded", workers, cohorts.assemble()["manifest"])
    c.check(
        identity["source"]["source_clean"] and identity["source"]["commit"] == SOURCE,
        "upstream code changed",
    )
    identity.pop("id")
    jobs = {"dual_" + k: (v, {"morph": model}) for k, v in panel.items()}
    identity.update(
        schema="v4r-correction-dual-evaluation/1",
        diagnostic=dict(
            batch_size=40,
            batches={k: c.content_hash(v[0]) for k, v in jobs.items()},
            test_used=False,
            development_only=True,
            panel=PANEL,
            priority=PRIORITY,
            driver=c.file_sha256(Path(__file__)),
            package=c.file_sha256(path),
            declaration=c.file_sha256(HERE / "run_repair.py"),
        ),
        correction_pilot=dict(
            source=h.MODELS["abc1"],
            candidate=model["sha256"],
            original_experiment=h.EXPERIMENTS["abc"],
            rule=dual.RULE,
        ),
    )
    return dict(identity, id=c.content_hash(identity)), jobs, panel


def run(root, policy, workers, first_only=False):
    limit = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    c.check(
        1 <= workers <= min(44, limit, int(os.getenv("SLURM_CPUS_PER_TASK", limit))), "worker budget"
    )
    root = root.resolve()
    c.check(
        not any(x.is_relative_to(root) or root.is_relative_to(x) for x in (HERE, c.ROOT)),
        "output cannot overlap code",
    )
    with h._store_initialization_lock(root):
        c.check(
            not (root / "done.json").exists() and not list(root.rglob("errors")), "sealed or failed run"
        )
        c.check(
            not root.exists() or not any(root.iterdir()) or (root / "identity.json").is_file(),
            "unbound output",
        )
        meta, jobs, panel = bind(workers, policy)
        b.save(root / "identity.json", meta)
        b.save(root / "panel.json", panel)
        c.runtime()
        plan = mixed(root, meta, "dual", jobs, PRIORITY, dry=True)
        c.check(plan["total"] == 80, "wrong task count")
        print("DUAL_PREFLIGHT_OK", meta["id"], plan, flush=True)
        if first_only:
            cases, models = jobs["dual_abc"]
            items = b.prepare(root / "morph", meta, "dual_abc", c.NET, cases, models["morph"])
            (first,) = [x for x in items if x[3]["case_id"] == PRIORITY[0]]
            b.init_worker({("dual_abc", "morph"): models["morph"]})
            b.check_stop(root)
            _, row = b.work(first)
            b.progress(root, "first_record", case=row["case_id"], outcome=row["failure_category"])
            return
        results = mixed(root, meta, "dual", jobs, PRIORITY, expected=plan)
        c.check(bind(workers, policy)[0] == meta, "identity drift")
        scores = {
            k: dict(
                n=len(v["morph"]),
                hits=sum(r["hit"] for r in v["morph"]),
                index=c.file_sha256(root / "morph" / k / "index.json"),
            )
            for k, v in results.items()
        }
        b.save(
            root / "done.json",
            dict(
                status="COMPLETE",
                flights=80,
                test_used=False,
                adopted=False,
                experiment=meta["id"],
                scores=scores,
            ),
        )
        print(scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first-only", action="store_true")
    a = parser.parse_args()
    run(a.out, a.policy, a.workers, a.first_only)
