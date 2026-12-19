"""Standalone training entry. This module never imports the archived v8 checkpoint."""

import argparse
import os
from pathlib import Path
import launch
from app import balanced, contract as c, runner, batches


def validate(smoke, workers):
    design = balanced.validate(balanced.assemble(smoke))
    meta = c.identity(17, balanced.VARIANT, workers, design["manifest"], "uniform")
    c.check(
        meta["source"]["source_clean"] and meta["source"]["commit"] == balanced.SOURCE,
        "wrong upstream source",
    )
    train = design["train"][0]
    held = set(design["holdout"])
    nfit = meta["design"]["plan"]["fitted_cases"]
    c.check(
        [q["case_id"][:-2] in held for q in train] == [False] * nfit + [True] * (len(train) - nfit),
        "bad holdout",
    )
    for idx in range(meta["design"]["rounds"]):
        n = idx + 1
        for method, key, items in [
            (c.LABEL, f"round_{idx:02d}", train),
            (c.NET, f"development_v{n:02d}", design["dev"]),
        ]:
            c.check(
                batches.expected_digest(meta, key, method) == c.content_hash(items),
                "different panel",
            )
        if n > 1:
            for role in ("parent", "candidate"):
                c.check(
                    batches.expected_digest(meta, f"{role}_v{n:02d}", c.NET)
                    == c.content_hash(design["gate"][idx - 1]),
                    "gate mismatch",
                )
    print(
        "BALANCED_PREFLIGHT_OK",
        meta["id"],
        meta["design"]["plan"]["profile"],
        dict(
            fit=nfit,
            holdout=len(train) - nfit,
            development=len(design["dev"]),
            gates=len(design["gate"]),
            workers=workers,
            formal_test=False,
        ),
        flush=True,
    )
    return meta, design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "prepare", "train", "verify"))
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--workers", type=int, required=True, choices=range(1, 45), metavar="1..44")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    c.check(launch.SRC == c.ROOT.resolve(), "different source")
    meta, design = validate(args.profile == "smoke", args.workers)
    if args.action == "check":
        return
    c.check(args.out is not None, "explicit output required")
    out = args.out.resolve()
    c.check(
        not any(out.is_relative_to(p) or p.is_relative_to(out) for p in (launch.SRC, launch.BASE)),
        "output must be separate",
    )
    if args.action == "prepare":
        batches.save(out / "prepared.json", meta)
        batches.save(out / "cohorts.json", design)
        return
    if args.action == "verify":
        from app.balanced_report import verify

        return verify(out, meta, design)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    c.check(
        args.workers <= min(cpus, int(os.getenv("SLURM_CPUS_PER_TASK", cpus))),
        "worker allocation exceeded",
    )
    runner.execute(out, meta, design)


if __name__ == "__main__":
    main()
