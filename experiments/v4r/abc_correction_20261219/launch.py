"""Isolated seed-17 driver. No independent test-set access or implicit submission."""

import argparse
import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = Path(os.environ["LABEL_SRC"]).resolve()
os.environ["TARGET_RL_CONFIG"] = "configs/v4r_decision_restart_s23.yaml"
os.environ["CERTIFIED_FLIGHT_REQUIRE_COMPILED"] = "1"
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(BASE), str(SRC / "src"), str(SRC)]
from app import cohorts, contract as c, head_panel, runner
from app.batches import expected_digest
from app.fitting import Aggregate


def validate(variant, workers, correction_mode="uniform"):
    design = cohorts.build(variant)
    manifest = design["manifest"]
    meta = c.identity(17, variant, workers, manifest, correction_mode)
    c.check(meta["source"]["source_clean"], "upstream worktree is dirty")
    fold = Aggregate(True, meta, design["holdout"]).held
    for i in range(manifest["rounds"]):
        k = i if variant == "fresh" else 0
        train = design["train"][k]
        c.check(
            expected_digest(meta, f"round_{i:02d}", c.LABEL) == manifest["train"][k]["cases_sha256"],
            "collection schedule mismatch",
        )
        flags = [case["case_id"][:-2] in fold for case in train]
        c.check(flags == [False] * 600 + ([True] * 200 if not k else []), "wrong validation split")
        c.check(
            expected_digest(meta, f"development_v{i + 1:02d}", c.NET)
            == manifest["dev"]["cases_sha256"],
            "development schedule mismatch",
        )
        if i:
            for role in ("parent", "candidate"):
                key = f"{role}_v{i + 1:02d}"
                c.check(
                    expected_digest(meta, key, c.NET) == manifest["gate"][i - 1]["cases_sha256"],
                    "admission schedule mismatch",
                )
    print(
        json.dumps(
            dict(
                variant=variant,
                identity=meta["id"],
                source=meta["source"]["commit"],
                initial=len(design["train"][0]),
                later=len(design["train"][-1]),
                dev=len(design["dev"]),
                gates=len(design["gate"]),
                formal_test=False,
            )
        ),
        flush=True,
    )
    return meta, design


def main():
    p = argparse.ArgumentParser(description=__doc__)
    jobs = p.add_subparsers(required=True, dest="command")
    for name in ("check", "prepare-cross", "cross", "train"):
        cmd = jobs.add_parser(name)
        cmd.add_argument("--workers", type=int, default=1, choices=range(1, 45), metavar="1..44")
        if name in ("check", "train"):
            cmd.add_argument("--correction-mode", choices=("uniform", "dual"), default="uniform")
        if name != "check":
            cmd.add_argument("--out", type=Path, required=True)
        if name == "train":
            cmd.add_argument("--variant", choices=("anchored", "fresh"), required=True)
    args = p.parse_args()
    c.check(SRC == c.ROOT.resolve() and BASE == cohorts.BASE, "incorrect project root")
    if args.command == "check":
        for variant in ("anchored", "fresh"):
            validate(variant, args.workers, args.correction_mode)
        print("PREFLIGHT_OK (no flights)")
        return

    output = args.out.resolve()
    c.check(
        not any(
            output.is_relative_to(path) or path.is_relative_to(output)
            for path in (SRC, BASE / "evidence", BASE / "inputs", BASE / "app")
        ),
        "use independent output directory",
    )
    if args.command in ("train", "cross"):
        cpus = (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        )
        c.check(
            args.workers <= min(cpus, int(os.getenv("SLURM_CPUS_PER_TASK", cpus))),
            "workers exceed allocation",
        )
    if args.command == "train":
        meta, design = validate(args.variant, args.workers, args.correction_mode)
        runner.execute(output, meta, design)
    else:
        info = head_panel.execute(output, BASE / "evidence", args.workers, run=args.command == "cross")
        print(
            json.dumps({k: v for k, v in info.items() if k not in ("summary", "indices")}), flush=True
        )


if __name__ == "__main__":
    main()
