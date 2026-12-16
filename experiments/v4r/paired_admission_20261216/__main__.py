"""Explicit entry point. Preparing an experiment never launches an evaluator."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def setup():
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "src"))
    os.environ["TARGET_RL_CONFIG"] = "configs/v4r_decision_restart_s23.yaml"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    for k in (
        "CF_RUNTIME",
        "TARGET_RL_LIBRARY",
        "AOA_OBJECTIVE",
        "AOA_SURROGATE",
        "AOA_SAFETY_VARIANT",
        "V4R_LOCAL_SIM",
    ):
        os.environ.pop(k, None)
    os.environ["CERTIFIED_FLIGHT_REQUIRE_COMPILED"] = "1"


def main():
    setup()
    from target_rl.plan_identity import _store_initialization_lock

    from .batches import save
    from .cohorts import build
    from .contract import CFG, RULES, SEEDS, P, check, identity
    from .panel import execute_panel, prepare_panel
    from .runner import adjusted_rule, execute

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "diagnose", "prepare-heads", "diagnose-heads"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--workers", type=int, default=44)
    parser.add_argument("--variant", choices=tuple(RULES["variants"]), default="guarded")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    diagnostic = args.mode in ("diagnose", "prepare-heads", "diagnose-heads")
    if diagnostic != (args.reference is not None):
        parser.error("provide --reference only for a diagnostic panel")
    if diagnostic and (args.seed != 17 or args.variant != "guarded"):
        parser.error("diagnostics use historical seed 17 and no training variant")
    if not 1 <= args.workers <= 44:
        parser.error("worker count must be between 1 and 44")
    root = args.out.resolve()
    if args.mode in ("prepare-heads", "diagnose-heads"):
        from .head_panel import execute as heads

        result = heads(root, args.reference, args.workers, args.mode == "diagnose-heads")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.mode != "prepare":
        ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        check(
            args.workers <= min(ncpu, int(os.environ.get("SLURM_CPUS_PER_TASK", ncpu))),
            "worker count exceeds available CPUs",
        )
    n = P["maximum_generations"]
    design = build(CFG, args.seed, n, crossed=args.variant == "crossed")
    meta = identity(args.seed, args.variant, args.workers, design["manifest"])
    if args.mode == "run":
        execute(root, meta, design)
    elif args.mode == "diagnose":
        execute_panel(root, args.reference, design, meta)
    else:
        cross, blocks = prepare_panel(design)
        refresh = RULES["variants"][args.variant]["refresh"]
        manifest = design["manifest"]
        schedule = [
            dict(
                generation=i + 1,
                train=manifest["train"][i if refresh else 0]["cases_sha256"],
                gate=manifest["gate"][i - 1]["cases_sha256"] if i else None,
                dev=manifest["dev"]["cases_sha256"],
            )
            for i in range(n)
        ]
        if args.variant == "crossed":
            for row, entry in zip(schedule[1:], manifest["train"][1:], strict=True):
                row["crossing"] = entry["crossing"]
        summary = dict(
            status="PREPARED_ONLY",
            experiment=meta["id"],
            source_clean=meta["source"]["source_clean"],
            seed=args.seed,
            variant=args.variant,
            workers=args.workers,
            sampling=manifest["name"],
            variant_settings=RULES["variants"][args.variant],
            max_cases_two_arms=2 * P["batch_flights"] * (2 + 4 * (n - 1)),
            diagnostic_cases_two_arms=2 * sum(map(len, blocks.values())),
            admission=adjusted_rule(),
            generations=n,
            train_pairs=400,
            holdout_pairs=100,
            gate_pairs=400,
            development_pairs=400,
            test_access=False,
            flights_run=0,
        )
        with _store_initialization_lock(root):
            check(not root.exists() or not any(root.iterdir()), "prepare requires a new directory")
            save(root / "identity.json", meta)
            save(root / "schedule.json", schedule)
            save(root / "panel.json", cross)
            save(root / "prepared.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
