"""Paired regression impact for all 128 cases. Keep fit and holdout disjoint."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .cohorts import load_archive, diagnose
from .followup import _predict
from .metrics import compare_panel
from .visits import load_panels, check, sha, model_v9
from .__main__ import table, dump


def read_verified(receipt, complete, key):
    raw = (receipt / key).read_bytes()
    check(sha(raw) == complete["artifacts"][key], f"changed artifact {key}")
    return json.loads(raw)


def impact(archive, receipt, source, original=False):
    a = load_archive(archive)
    m = model_v9(archive, a)
    complete = json.loads((receipt / "complete.json").read_bytes())
    check(complete["historical_experiment"] == a.meta["experiment"] and
          complete["stage"] == "ablation" and not complete["test_access"], "wrong experiment")
    regressions = []
    for role in ["baseline", "balanced"]:
        fit = read_verified(receipt, complete, role+"_regression.json")
        check(fit["role"] == role and fit["original_v9_sha"] == m["sha256"]
              and fit["config"] == m["training"] and fit["seed"] == m["seed"]+1
              and fit["mean"] == m["obs_mean"] and fit["std"] == m["obs_std"]
              and fit["delta"] == m["delta"], "checkpoint mismatch")
        regressions.append(fit["weights"])
    train, val, _ = load_panels(a, m, source, original=original)
    hard = {r["case"]: r for r in diagnose(a)["rows"] if r["group128"]}
    stats, rows = {}, []
    for fold, panel in [("fit", train), ("holdout", val)]:
        mask = [k in hard for k in panel.cases]
        keys = panel.cases[mask]
        check(set(keys) == {k for k, r in hard.items() if r["fold"] == fold}, "missing cases")
        predictions = [_predict(weights, panel.x[mask]) for weights in regressions]
        info, cases = compare_panel(keys, panel.scenarios[mask],
                                    {k: r["segment"] for k,r in hard.items()},
                                    panel.y[mask], *predictions)
        changes = Counter()
        for item in cases:
            k = item["case"]
            item.update(fold=fold, stratum=hard[k]["stratum"],
                        delta_mse=item["balanced_mse"] - item["baseline_mse"],
                        task_effect="UNMEASURED")
            changes["lower" if item["delta_mse"] < 0 else
                    "higher" if item["delta_mse"] > 0 else "equal"] += 1
        stats[fold] = dict(info, paired_case_counts=dict(changes))
        rows.extend(cases)
    return stats, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--compact", type=Path)
    group.add_argument("--original", type=Path)
    args = parser.parse_args()
    source = args.compact or args.original
    check(all(not args.out.resolve().is_relative_to(p.resolve())
              for p in [args.receipt, args.archive, source]), "separate output required")
    stats, rows = impact(args.archive, args.receipt, source, original=args.original is not None)
    args.out.mkdir(parents=True, exist_ok=False)
    table(args.out / "impact128.csv", rows)
    dump(args.out / "impact_summary.json", stats)
    for key, summary in stats.items():
        print(key, summary["paired_case_counts"], summary["overall"]["metrics"]["mse"])
