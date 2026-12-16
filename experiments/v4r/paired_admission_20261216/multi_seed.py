"""Read-only summaries of completed runs on the common development cohort."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

from target_rl.plan_identity import content_hash, file_sha256

from .contract import BASE_RULES, RULES, SEEDS, check, check_sampling, encode, read


def collect(folders):
    results = {}
    common = set()
    for folder in folders:
        done = read(folder / "done.json")
        check(done["status"] == "COMPLETE" and done["test_used"] is False, "incomplete study")
        for name in ["identity.json", "paired_development.json"]:
            check(done["files"][name] == file_sha256(folder / name), "changed study summary")
        meta = read(folder / "identity.json")
        report = read(folder / "paired_development.json")
        seed = meta["seed"]
        check(seed in SEEDS and seed not in results, "duplicate or unknown seed")
        check_sampling(seed, meta["variant"], meta["design"])
        check(
            meta["id"]
            == done["experiment"]
            == report["experiment"]
            == content_hash({k: v for k, v in meta.items() if k != "id"})
            and meta["test_access"] is False
            and report["seed"] == seed
            and report["test_used"] is False
            and "diagnostic" not in meta
            and report["variant"] == meta["variant"]
            and meta["rules"] in (BASE_RULES, RULES)
            and meta["variant"] in meta["rules"]["variants"],
            "identity mismatch",
        )
        common.add(
            content_hash(
                dict(
                    study={k: v for k, v in meta.items() if k not in ("id", "seed", "design")},
                    dev=meta["design"]["dev"],
                    gates=meta["design"]["gate"],
                )
            )
        )
        row = dict(seed=seed, experiment=meta["id"], cases=done["flights"])
        for arm in ("fixed", "morph"):
            result = report["arms"][arm]
            selected = done["selected"][arm]
            dev = result["development"]
            check(
                result["selection"] == selected
                and dev["cases"] == 800
                and dev["hits"] == selected["current"]["development_hits"]
                and 0 <= dev["hits"] <= 800,
                "unexpected development cohort or winner",
            )
            row[arm] = dict(
                retained=selected["current"]["generation"],
                hits=dev["hits"],
                rate=dev["hits"] / 800,
                mean_G=dev["mean_G"],
                failures=dev["failure_categories"],
                stopped_at=selected["generation"],
                stop=selected["stop"],
            )
        row["paired_delta"] = row["morph"]["rate"] - row["fixed"]["rate"]
        results[seed] = row
    check(len(common) == 1, "incompatible variants, data or environments")
    check(set(results) == set(SEEDS), "all five independent seeds required")
    ordered = [results[s] for s in SEEDS]
    stats = {}
    for key in ("fixed", "morph", "paired_delta"):
        vals = [r[key]["rate"] if key != "paired_delta" else r[key] for r in ordered]
        stats[key] = dict(mean=mean(vals), between_seed_sample_sd=stdev(vals))
    return dict(
        descriptive_only=True,
        variant=meta["variant"],
        seeds=ordered,
        summary=stats,
        development_scenarios=400,
        development_cases_per_seed=800,
        test_used=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs=5, type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    check(
        not any(args.out.resolve().is_relative_to(x.resolve()) for x in args.folders),
        "separate output required",
    )
    summary = collect(args.folders)
    with args.out.open("xb") as f:
        f.write(encode(summary) + b"\n")


if __name__ == "__main__":
    main()
