"""Descriptive replay on held R9 rows. No parameter update or selection."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from .cohorts import diagnose, load_archive
from .metrics import compare_panel
from .score_check import score_summary
from .visits import CHANGE, check, model_v9, sha


def _predict(params, x):
    from target_rl.v4r.policy_control import forward
    return 1 / (1 + np.exp(-forward([np.asarray(p) for p in params], x)[0]))


def compare_followup(archive: Path, receipt: Path):
    """The two fitted regressions share the historical student's row support."""
    a = load_archive(archive)
    model = model_v9(archive, a)
    complete = json.loads((receipt / "complete.json").read_bytes())
    check(complete["stage"] == "ablation" and complete["historical_experiment"] == a.meta["experiment"]
          and complete["test_access"] is False and complete["policy_promotion"] is False,
          "incorrect ablation identity")
    fits = {}
    for role in ("baseline", "balanced"):
        name = role + "_regression.json"
        raw = (receipt / name).read_bytes()
        check(sha(raw) == complete["artifacts"][name], "altered regression file")
        d = json.loads(raw)
        check(d["role"] == role and d["schema"] == "offline-correction-ablation/1"
              and d["seed"] == model["seed"] + 1 and d["config"] == model["training"]
              and d["original_v9_sha"] == model["sha256"] and d["delta"] == model["delta"]
              and d["mean"] == model["obs_mean"] and d["std"] == model["obs_std"],
              "mismatched fit")
        fits[role] = d["weights"]

    raw = (archive / "data/held_09.json.gz").read_bytes()
    check(sha(raw) == "0699bbeee2f70a107d51111434322857060967bf26d117641f0aa4db4b0b3b8e",
          "R9 holdout hash mismatch")
    held = json.loads(gzip.decompress(raw))
    expected = {k for k in a.key if a.fold[k] == "holdout"}
    check(set(held) == expected, "fold mismatch")
    ids, obs, y = [], [], []
    delta = np.asarray(model["delta"])
    for k, samples in held.items():
        audit = a.lab[9][k]
        js = [s[0] for s in samples]
        check(js == sorted(set(js)) and js[0] == 0 and js[-1] < audit[1]
              and len(js) == audit[2] + 1, "row index mismatch")
        changed = 0
        for _, x, target in samples[1:]:
            diff = np.asarray(target) - np.asarray(x[-len(delta):])
            changed += int(np.any(diff))
            ids.append(k)
            obs.append(x)
            y.append((diff + delta)/(2 * delta))
        check(changed == audit[10].get(CHANGE, 0), "class drift")
    x = (np.asarray(obs) - model["obs_mean"]) / model["obs_std"]
    labels = np.asarray(y)
    ids = np.asarray(ids)
    scenarios = np.array([a.key[k] for k in ids])
    base, alt = [_predict(fits[k], x) for k in ("baseline", "balanced")]
    rows = diagnose(a)["rows"]
    groups = {r["case"]: r["early_group"] for r in rows}
    stats, paired = compare_panel(ids, scenarios, groups, labels, base, alt)
    hard = {r["case"] for r in rows if r["group128"] and r["case"] in expected}
    keep = np.isin(ids, list(hard))
    hs, _ = compare_panel(ids[keep], scenarios[keep], groups, labels[keep], base[keep], alt[keep])
    absent = sorted(expected - set(ids))
    stats.update(schema="v4r-historical-row-replay/1", visit=9, fit_rounds=list(range(9)),
                 behavior="historical_v9", task_effect="UNMEASURED", test_access=False,
                 holdout_cases=len(expected), absent=absent,
                 absent_by_group=dict(Counter(groups[k] for k in absent)),
                 retrospective_128_holdout=hs["overall"], hard_absent=sorted(hard - set(ids)),
                 artifacts={k:v for k,v in complete["artifacts"].items() if k.endswith("_regression.json")})
    scores = score_summary(a, [r["case"] for r in rows if r["group128"]])
    return dict(summary=stats, cases=paired, historical_scores=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(all(not args.out.resolve().is_relative_to(p.resolve())
              for p in [args.receipt, args.archive]), "separate replay report required")
    data = compare_followup(args.archive, args.receipt)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
