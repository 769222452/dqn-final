"""Build and evaluate one pre-specified repair on 40 + 40 development tasks."""

import argparse
import os
from pathlib import Path
import launch  # noqa: F401  (bootstrap the pinned source and runtime)
from app import batches as b, cohorts, contract as c, head_panel as h, repair
from app.dynamic import mixed

HERE = Path(__file__).resolve().parent
SOURCE = "dc36edb1f952733b2d5584fbd69e3f8bfe08f6dd"
PANEL = "6a7270d24864ffcb0a23ff9d814ebcb5df6411b01ec9badb9d17ec91cab51572"
PRIORITY = ["abc17_development_37180057_0"]


def bind(workers, path):
    expected = h.panels(h.reference_models(HERE / "evidence"))
    c.check(
        c.content_hash(expected) == PANEL and expected == c.read(HERE / "validation/cross/panel.json"),
        "development panel changed",
    )
    model = repair.package(HERE / "evidence", path)
    original = c.identity(17, "guarded", workers, cohorts.assemble()["manifest"])
    c.check(
        original["source"]["source_clean"] and original["source"]["commit"] == SOURCE,
        "upstream code changed",
    )
    original.pop("id")
    jobs = {"repair_" + name: (block, {"morph": model}) for name, block in expected.items()}
    original.update(
        schema="v4r-correction-repair-evaluation/1",
        diagnostic=dict(
            batch_size=40,
            batches={k: c.content_hash(v[0]) for k, v in jobs.items()},
            test_used=False,
            development_only=True,
            fit=False,
            priority=PRIORITY,
            driver=c.file_sha256(Path(__file__)),
            package=c.file_sha256(path),
            panel=PANEL,
            sources=list(repair.SOURCES),
        ),
        head_panel={k: model["sha256"] for k in jobs},
    )
    meta = dict(original, id=c.content_hash(original))
    return meta, jobs, expected


def run(root, workers, preflight=False):
    limit = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    c.check(
        1 <= workers <= min(44, limit, int(os.getenv("SLURM_CPUS_PER_TASK", limit))), "worker budget"
    )
    root = Path(root).resolve()
    c.check(
        not any(x.is_relative_to(root) or root.is_relative_to(x) for x in (HERE, c.ROOT)),
        "output cannot overlap code",
    )
    path = root / "repair_s17.json"
    with h._store_initialization_lock(root):
        c.check(
            not (root / "done.json").exists() and not list(root.rglob("errors")), "sealed or failed run"
        )
        c.check(
            not root.exists()
            or not any(root.iterdir())
            or ((root / "identity.json").is_file() and path.is_file()),
            "unbound output",
        )
        meta, jobs, panel = bind(workers, path)
        b.save(root / "identity.json", meta)
        b.save(root / "panel.json", panel)
        c.runtime()
        plan = mixed(root, meta, "repair", jobs, PRIORITY, dry=True)
        c.check(plan["total"] == 80, "incomplete development panel")
        print("PREFLIGHT_OK", meta["id"], plan, flush=True)
        if preflight:
            return
        result = mixed(root, meta, "repair", jobs, PRIORITY, expected=plan)
        c.check(bind(workers, path)[0] == meta, "identity drift")
        scores = {
            k: dict(
                n=len(v["morph"]),
                hits=sum(r["hit"] for r in v["morph"]),
                index=c.file_sha256(root / "morph" / k / "index.json"),
            )
            for k, v in result.items()
        }
        b.save(
            root / "done.json",
            dict(
                status="COMPLETE",
                experiment=meta["id"],
                scores=scores,
                flights=80,
                test_used=False,
                adopted=False,
            ),
        )
        print(scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run(args.out, args.workers, args.preflight)
