"""Frozen-label ablation CLI. No simulation, promotion, development or test stage."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import platform
import time

import numpy as np

from .cohorts import load_archive, diagnose, select_pilot
from .visits import check, load_panels, model_v9, sha
from .weights import case_weights, fit_balanced
from .metrics import compare_panel


def dump(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _audit_callback(file):
    writer = None

    def add(row):
        nonlocal writer
        if writer is None:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
    return add


def mass_summary(panel, groups, weights):
    result = {}
    for label, members in groups.items():
        mask = np.isin(panel.cases, list(members))
        changed = mask & panel.changed
        result[label] = dict(cases=len(members), represented=len(set(panel.cases[mask])),
                             rows=int(mask.sum()), changed=int(changed.sum()),
                             weighted_mass=float(weights[mask].sum()),
                             weighted_change=float(weights[changed].sum()))
    return result


def _prediction(params, x):
    from target_rl.v4r.policy_control import forward
    return 1. / (1. + np.exp(-forward(params, x)[0]))


def regression(out, a, model, source, original, diagnosis):
    from target_rl.v4r.policy_control import _train_head
    with gzip.open(out / "label_audit.csv.gz", "xt", encoding="utf8", newline="") as f:
        write_row = _audit_callback(f)
        rejected = Counter()
        def observe(row):
            write_row(row)
            if (row["collection"] == 0 and row["role"] == "correction"
                    and a.m[0][row["case"]][1] == "CERTIFICATION_REJECTED"):
                reason = row["stop_reason"] if row["disposition"] == "excluded" else row["status"]
                rejected[reason or "UNRECORDED"] += 1
        train, val, missing = load_panels(a, model, source, original=original, audit_row=observe)
    weights = case_weights(train.cases, train.changed)
    leverage = dict(max_weight=float(weights.max()), above_10=int((weights > 10).sum()),
                    above_50=int((weights > 50).sum()),
                    weight_ess=float(weights.sum()**2/(weights @ weights)),
                    original_rows=len(weights), effective_rank="row_mass_only")
    print("WEIGHT_LEVERAGE", leverage, flush=True)
    grouped = {k: [r["case"] for r in diagnosis["rows"] if r[k] and r["fold"] == "fit"]
               for k in ("group128", "group117", "early138")}
    all_fit = {k for k, value in a.fold.items() if value == "fit"}
    grouped.update(others=all_fit-set(grouped["group128"]), all=all_fit)
    masses = mass_summary(train, grouped, weights)
    print("FIT_PANEL", len(train.y), "VALIDATION", len(val.y), flush=True)
    original_hash = model["sha256"]
    cfg = model["training"]
    seed = model["seed"] + 1  # The original correction head uses fit_seed + head index.
    common = (train.x, train.y, val.x, val.y, model["hidden"], seed, cfg)
    historical = _prediction([np.asarray(t) for t in model["correction_head"]], val.x)
    actual = float(np.mean((historical-val.y) ** 2))
    expected = float(np.mean(np.square(model["correction_diagnostics"]["holdout_rmse"])))
    check(abs(actual-expected) < 1e-10, "archived model failed its original panel")
    print("VERIFIED_V9", actual, flush=True)
    names = ("baseline", "balanced")
    fitted, costs, curves = {}, {}, {}
    for name in names:
        t = time.monotonic()
        if name == "baseline":
            params, diag = _train_head(*common)
            curve = diag["history"]
        else:
            params, curve = fit_balanced(*common, weights)
        costs[name] = time.monotonic() - t
        curves[name] = curve
        fitted[name] = _prediction(params, val.x)
        # Non-deployable experiment format. A checkpoint is not a promoted policy.
        dump(out / (name + "_regression.json"), dict(
            schema="offline-correction-ablation/1", original_v9_sha=original_hash,
            role=name, seed=seed, config=cfg, curve=curve, mean=model["obs_mean"],
            std=model["obs_std"], weights=[v.tolist() for v in params],
            delta=model["delta"], best_observed_loss=min(v for _, v in curve)))
        print(name, len(curve), costs[name], flush=True)
    groups = {r["case"]: r["early_group"] for r in diagnosis["rows"]}
    result, paired = compare_panel(val.cases, val.scenarios, groups, val.y,
                                   fitted["baseline"], fitted["balanced"])
    # No training or selection can consume the R9 outcome-dependent subgroup.
    ids = {r["case"] for r in diagnosis["rows"] if r["group128"] and r["fold"] == "holdout"}
    mask = np.isin(val.cases, list(ids))
    hard, _ = compare_panel(val.cases[mask], val.scenarios[mask], groups, val.y[mask],
                            fitted["baseline"][mask], fitted["balanced"][mask])
    result["retrospective_128_holdout"] = hard["overall"]
    result["coverage"] = dict(holdout_cases=sum(v == "holdout" for v in a.fold.values()),
                              absent=sorted(set(a.key)-all_fit-set(val.cases)),
                              hard_cases=len(ids), hard_absent=sorted(ids-set(val.cases)),
                              visits_without_corrections=missing)
    result.update(schema="offline-comparison/1", v9_model_sha256=original_hash,
                  original_holdout_mse=actual, fit_case_mass=masses, seconds=costs,
                  weight_concentration=leverage, r0_rejected_corrections=dict(rejected),
                  seed=seed, proxy_only=True, task_effect="UNMEASURED",
                  historical_refit_max_abs_diff=float(np.max(abs(fitted["baseline"]-historical))),
                  steps={k: curves[k][-1][0] for k in names})
    table(out / "validation_cases.csv", paired)
    dump(out / "comparison.json", result)
    return result


def run(archive, out, source=None, *, original=False):
    start = time.monotonic()
    out = Path(out).resolve()
    for path in (archive, source):
        if path is not None:
            check(not out.is_relative_to(Path(path).resolve()), "use a separate output directory")
    a = load_archive(Path(archive))
    pilot = select_pilot(a)
    diagnosis = diagnose(a)
    out.mkdir(parents=True, exist_ok=False)
    table(out / "training_cases.csv", diagnosis["rows"])
    table(out / "historical128.csv", [r for r in diagnosis["rows"] if r["group128"]])
    dump(out / "cohorts.json", diagnosis["summary"])
    dump(out / "audit_panel.json", pilot)
    print("COHORTS", diagnosis["summary"]["group128"], pilot["sha256"], flush=True)
    if source is not None:
        regression(out, a, model_v9(archive, a), source, original, diagnosis)
    sources = {p.name: sha(p.read_bytes()) for p in Path(__file__).parent.iterdir()
               if p.suffix in (".py", ".json")}
    dump(out / "complete.json", dict(
        schema="v4r-outcome-study/1", stage="ablation" if source else "cohort_audit",
        historical_experiment=a.meta["experiment"], study_files=sources,
        wall_seconds=time.monotonic()-start, python=platform.python_version(), numpy=np.__version__,
        artifacts={p.name: sha(p.read_bytes()) for p in out.iterdir() if p.is_file()},
        evaluation="internal_holdout_only", test_access=False, new_simulations=0,
        policy_promotion=False))
    print("OFFLINE_STUDY_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--compact", type=Path, help="Verified compact visits R0..R8")
    files.add_argument("--original", type=Path, help="Historical indexed results directory")
    args = parser.parse_args()
    run(args.archive, args.out, args.compact or args.original, original=args.original is not None)
