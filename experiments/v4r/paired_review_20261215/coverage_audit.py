"""Read-only audit of target support and paired development evidence.

Run from the repository root with PYTHONPATH=src. The two roots contain the
original archived work packages and downloaded results, respectively. No
simulation, fitting, test-set reads or changes to the original protocols.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from target_rl import config
from target_rl.plan_identity import content_hash, file_sha256
from target_rl.region import edge_depth
from target_rl.v4r import contracts
from target_rl.v4r.paired_evidence import (
    audit_rows, number, require_valid, strict_json, validate_manifest,
)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=4)
def _region(filename):
    return contracts.region({"v4r": {"region_file": filename}})


def training_zone(case, cfg):
    """Original rejection rule at the recorded coordinates, after rounding.

    F/M refer to the sampling strata. Neither polygon establishes feasibility.
    The historical sampler tested unrounded draws before rounding to 0.001.
    """
    target = case["target"]
    coords = (target["range_km"], target["speed_mps"])
    _check(all(map(number, coords)), "invalid target coordinates")
    p = np.array([coords], dtype=float)
    r = _region(cfg["v4r"]["region_file"])
    if not contracts._inside_batch(r["region"], p)[0]:
        return "outside"
    if edge_depth(p[0], r, cfg) < cfg["targets"]["v2"]["margin"]:
        return "outside"
    return "F" if contracts._inside_batch(r["fixed_hull"], p)[0] else "M"


def _clip(poly, boundary, margin):
    """Intersect a polygon with inward-offset half-planes of a CCW convex hull."""
    for a, b in zip(boundary, np.roll(boundary, -1, axis=0)):
        if not len(poly):
            break
        dx, dy = b - a
        distance = (poly - a) @ np.array([-dy, dx]) / np.hypot(dx, dy) - margin
        clipped = []
        for i, d in enumerate(distance):
            prev = distance[i - 1]
            if (d >= 0) != (prev >= 0):
                clipped.append(poly[i] + (poly[i - 1] - poly[i]) * d / (d - prev))
            if d >= 0:
                clipped.append(poly[i])
        poly = np.asarray(clipped)
    return poly


def _area(poly):
    if len(poly) < 3:
        return 0.
    x, y = (poly - poly[0]).T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def support_geometry(cfg):
    """Continuous target-plane areas only. No probabilities or outcome data."""
    r = _region(cfg["v4r"]["region_file"])
    v2 = cfg["targets"]["v2"]
    scale = np.array(v2["scale"])
    region = np.array(r["region"]) / scale
    support = _clip(region, region, v2["margin"])
    f = _clip(support, np.array(r["fixed_hull"]) / scale, 0.)
    area = _area(support)
    _check(area > 0, "empty sampling support")
    return dict(scale=scale.tolist(), margin=v2["margin"],
                support_fraction_of_historical_morph_hull=area / _area(np.array(r["morph_hull"]) / scale),
                M_area_fraction_of_support=1 - _area(f) / area,
                M_sampling_fraction=0.5)


def _read(path, expected=None):
    if expected is not None:
        _check(file_sha256(path) == expected, f"changed file: {path.name}")
    return strict_json(path.read_text(encoding="utf-8"))


def _identity(folder):
    x = _read(folder / "identity.json")
    _check(content_hash({k: v for k, v in x.items() if k != "id"}) == x["id"],
           f"identity mismatch: {folder.name}")
    return x


def _cohort(cases, cfg):
    validate_manifest(cases, ["audit"])
    _check(len(cases) == 800, "unexpected cohort size")
    groups = defaultdict(list)
    for c in cases:
        label = training_zone(c, cfg)
        _check(label == c["case_id"][-1], "recorded target disagrees with training stratum")
        groups[label].append([c["target"]["range_km"], c["target"]["speed_mps"]])
    result = {}
    for label, points in groups.items():
        x = np.array(points)
        span = np.ptp(x, axis=0)
        result[label] = dict(cases=len(x), distinct_targets=len(np.unique(x, axis=0)),
                             span_km_mps=span.tolist(),
                             fits_one_tolerance_box=bool(np.all(span <= 2 * np.array(
                                 [cfg["hit"]["range_km"], cfg["hit"]["speed_mps"]]))))
    return result


def _design(cases, cfg):
    counts = defaultdict(Counter)
    for case in cases:
        zone = training_zone(case, cfg)
        counts[case["panel"]][zone] += 1
    return {panel: {z: row[z] for z in ("F", "M", "outside")} for panel, row in counts.items()}


def _winner(rows):
    return min(rows, key=lambda r: (-int(r["development_hits"]), -float(r["development_mean_G"]),
                                    int(r["generation"]), int(r["seed"])))


def _selection(folder, fixed):
    done = _read(folder / "done.json")
    _check(done["status"] == "COMPLETE", "incomplete training archive")
    sel = _read(folder / "model_selection.json", done["files"]["model_selection.json"])
    path = folder / "generation_history.csv"
    _check(file_sha256(path) == done["files"][path.name], "generation history changed")
    with path.open(encoding="utf-8-sig", newline="") as f:
        history = list(csv.DictReader(f))
    winner = _winner(history)
    seed = sel["seed" if fixed else "selected_seed"]
    _check((int(winner["seed"]), int(winner["generation"])) == (seed, sel["selected_generation"]),
           "wrong development winner")
    if fixed:
        _check(not sel["test_used"] and sel["sha256"] == winner["file_sha256"], "fixed selection")
    else:
        _check(not sel["test_opened"] and file_sha256(folder / "identity.json") ==
               sel["identity_file_sha256"], "morph selection")
    return history, winner


def _development(path, expected, model, winner, cases, cfg, fixed=False):
    _check(file_sha256(path) == expected, "development rows changed")
    rows = [strict_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
    method = "dagger_fixed_s17" if fixed else "mbrl_policy"
    require_valid(audit_rows(rows, [method], cases, cfg=cfg), expected=len(cases))
    digest = winner["model_sha256" if fixed else "model_content_sha256"]
    _check(model["seed"] == int(winner["seed"]) and model["sha256"] == digest and
           all(r["controller"]["policy_sha256"] == digest for r in rows), "wrong development model")
    _check(sum(r["hit"] for r in rows) == int(winner["development_hits"]) and
           abs(np.mean([r["G"] for r in rows]) - float(winner["development_mean_G"])) < 1e-10,
           "development summary mismatch")
    return {r["case_id"]: r for r in rows}


def paired_development(fixed, morph, seed, n):
    """Resample complete F/M scenario pairs, conditional on selected checkpoints."""
    _check(fixed.keys() == morph.keys() and fixed, "unpaired development sets")
    groups = defaultdict(list)
    counts = Counter()
    by_stratum = {}
    for cid in sorted(fixed):
        a, b = fixed[cid], morph[cid]
        _check(all(a[k] == b[k] for k in ("scenario_id", "stratum", "target_range_km",
                                          "target_speed_mps")), "unpaired development cases")
        fh, mh = a["hit"], b["hit"]
        counts[("neither", "morph_only", "fixed_only", "both")[2 * int(fh) + int(mh)]] += 1
        s = by_stratum.setdefault(a["stratum"], dict(cases=0, fixed_hits=0, morph_hits=0))
        s["cases"] += 1
        s["fixed_hits"] += fh
        s["morph_hits"] += mh
        groups[a["scenario_id"]].append((a["stratum"], int(mh) - int(fh)))
    _check(all(sorted(s for s, _ in group) == ["F", "M"] for group in groups.values()),
           "incomplete scenario clusters")
    delta = np.array([sum(d for _, d in groups[g]) / 2 for g in sorted(groups)])
    rng = np.random.default_rng(seed)
    boot = [delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(n)]
    return dict(cases=len(fixed), scenarios=len(groups), by_stratum=by_stratum,
                paired={k: counts[k] for k in ("both", "fixed_only", "morph_only", "neither")},
                morph_minus_fixed=float(delta.mean()),
                descriptive_95pct=np.quantile(boot, [.025, .975]).tolist())


def diagnostic_split(bins, per_bin, seeds):
    """Optional offline subsamples of existing IDs, without using outcome labels.

    bins maps each stratum to a disjoint set of IDs. Each supplied seed draws
    per_bin IDs without replacement from the remaining records of each bin.
    This helper is never called by the historical audit or training pipeline.
    """
    _check(bins and seeds and len(set(seeds)) == len(seeds) and per_bin > 0, "invalid split request")
    pools = {k: sorted(values) for k, values in bins.items()}
    ids = [x for group in pools.values() for x in group]
    _check(len(ids) == len(set(ids)), "duplicate IDs across sampling bins")
    _check(all(len(group) >= per_bin * len(seeds) for group in pools.values()), "undersized bin")
    result = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        selected = {}
        for key in sorted(pools):
            pool = pools[key]
            take = set(rng.choice(len(pool), per_bin, replace=False))
            selected[key] = [x for i, x in enumerate(pool) if i in take]
            pools[key] = [x for i, x in enumerate(pool) if i not in take]
        result[seed] = selected
    return result


def training_manifest(cfg, bounds, expected):
    """Regenerate training targets only, preserving the original naming convention."""
    from dataclasses import asdict
    from target_rl.scenario import scenario
    lo, hi = bounds
    _check((lo, hi) == (84000, 84399), "expected the frozen seed 41 training cohort")
    region = contracts.region(cfg)
    cases = []
    for seed in range(lo, hi+1):
        sc = scenario(cfg['disturbance']['main_level'], seed, cfg)
        for label in ('F','M'):
            # Historical cases_for() used this prefix even on training manifests.
            name = f'test_{seed}_{contracts.STRATA[label]}'
            target = contracts._target(seed, label, name, region, cfg)
            cases.append(dict(case_id=f'ld_{seed}_{label}', scenario_id=f'{sc.level}_{seed}',
                              target_id=name, stratum=contracts.STRATA[label],
                              target=asdict(target), scenario=asdict(sc)))
    _check(content_hash(cases) == expected, "regenerated training cohort does not match archive")
    return cases


def run_audit(work, results):
    """Rebuild the development controls and full design counts from original archives."""
    fixed = results / "v4r_fixed17_20261214"
    morph = results / "v4r_dagger48_20261214"
    package = work / "v4r-fixed17-20261214"
    wide = _identity(results / "v4r_widepair_stopped_20261215")
    f_id, m_id = _identity(fixed), _identity(morph)
    cfg = wide["config"]
    _check(wide["frozen_parent"] == f_id["id"] and f_id["base_id"] == m_id["id"] and
           cfg == f_id["config"] and content_hash(cfg) == m_id["resolved_config_sha256"],
           "different reference experiments")
    _check(file_sha256(config.ROOT / cfg["v4r"]["region_file"]) == wide["region_sha256"],
           "historical region changed")
    _region.cache_clear()
    protocol = f_id["protocol"]
    train = _read(package / "fixed/train.json")
    dev = _read(package / "fixed/dev.json")
    cases = _read(work / "v4r-widepair-20261215/cases.json", wide["cases_hash"])
    _check(content_hash(train) == m_id["scenario_cohorts"]["17"] == f_id["cohorts"]["train"] and
           content_hash(dev) == m_id["development_cohort_sha256"] == f_id["cohorts"]["dev"],
           "different s17 training or development manifests")
    train_41 = training_manifest(cfg, protocol["training_seed_ranges"]["41"], m_id["scenario_cohorts"]["41"])
    history_f, f4 = _selection(fixed, True)
    history_m, m41 = _selection(morph, False)
    history_17 = [r for r in history_m if r["seed"] == "17"]
    m17 = _winner(history_17)
    _check([(int(r["seed"]), int(r["generation"])) for r in (f4, m17, m41)] ==
           [(17, 4), (17, 5), (41, 7)], "unexpected archive winners")
    f_model = _read(fixed / "fixed_policy_v04.json", f4["file_sha256"])["inner"]
    m_model = _read(work / "v4r-paper-20261214/s17_v05.json", m17["model_file_sha256"])
    other = _read(morph / "seed_41/policy_v07.json", m41["model_file_sha256"])
    _check(wide["model_content"] == {"fixed": f_model["sha256"], "morph": other["sha256"]},
           "wide selection changed")
    groups = sorted({c["case_id"].rsplit("_", 1)[0] for c in train})
    holdout = sorted(np.random.default_rng(17).choice(groups, len(groups) // 4, replace=False).tolist())
    _check(holdout == f_model["holdout_scenarios"] == m_model["holdout_scenarios"],
           "different s17 holdout folds")
    folder = fixed / "development_v04"
    index = _read(folder / "index.json", f4["development_sha256"])
    fixed_rows = _development(folder / "flights.jsonl", index["flights_sha256"], f_model,
                              f4, dev, cfg, fixed=True)
    same_rows = _development(package / "old_morph_s17_g05_dev.jsonl", m17["development_rows_sha256"],
                             m_model, m17, dev, cfg)
    selected_rows = _development(results / "v4r_network_pair_20261215/morph_s41_g07_dev.jsonl",
                                 m41["development_rows_sha256"], other, m41, dev, cfg)
    seed, n = protocol["bootstrap_seed"], protocol["bootstrap_replicates"]
    matched = next(r for r in history_17 if r["generation"] == f4["generation"])
    return dict(
        schema="v4r-coverage/1", experiment=wide["id"], cohorts=f_id["cohorts"],
        region_sha256=wide["region_sha256"], cases_sha256=wide["cases_hash"],
        training_s17=_cohort(train, cfg), training_s41=_cohort(train_41, cfg),
        train_s41_sha256=content_hash(train_41), development=_cohort(dev, cfg),
        geometry=support_geometry(cfg), design=_design(cases, cfg),
        selection=dict(rule="max development hits, then mean G, then earlier generation and lower seed",
                       fixed_generations=len(history_f), morph_generations=len(history_m),
                       morph_seeds=sorted({int(r["seed"]) for r in history_m}),
                       fixed_s17_generation=4, morph_s17_generation=5, morph_s41_generation=7,
                       common_s17_holdout=len(holdout), common_s17_fit=len(groups) - len(holdout),
                       morph_s17_generations=len(history_17),
                       changed_morph_dev_outcomes=sum(same_rows[c]["hit"] != selected_rows[c]["hit"]
                                                       for c in fixed_rows)),
        same_generation=dict(seed=17, generation=4, cases=len(dev), fixed_hits=int(f4["development_hits"]),
                             morph_hits=int(matched["development_hits"]), aggregate_only=True),
        bootstrap=dict(seed=seed, replicates=n, unit="whole scenario, F and M together"),
        same_seed=paired_development(fixed_rows, same_rows, seed, n),
        selected=paired_development(fixed_rows, selected_rows, seed, n),
        limits=["Development used for selection. Intervals do not correct for selection.",
                "Design counts include all planned sites, independent of run completion.",
                "Sampling support is assessed at rounded coordinates. It does not establish feasibility."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run_audit(args.work_root, args.results_root)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out.exists():
        _check(args.out.read_text(encoding="utf-8") == payload, "refusing to replace different output")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(payload)


if __name__ == "__main__":
    main()
