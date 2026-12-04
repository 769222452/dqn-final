"""Frozen scientific contract and disjoint scenario-cluster task manifests."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from target_rl import config
from target_rl.plan_identity import content_hash
from target_rl.region import edge_depth
from target_rl.scenario import Target, scenario

from .actions import manifest_json
from .observation import names_units, NAMES_UNITS
from .profiles import is_day, is_hitguard, validate_day, workload


SPLIT_NAMES = ("dev", "train", "acceptance", "test")
STRATA = {"F": "sampled_fixed_hull_inside", "M": "sampled_fixed_hull_outside"}


def validate(cfg: dict) -> None:
    """Refuse a file that uses the V4R name but changes the inherited physics."""
    runtime = cfg["chain"]["runtime"]
    root = config.ROOT
    rt = json.loads((root / runtime).read_text(encoding="utf-8"))
    p = rt["physical"]
    mission = json.loads((root / p["mission"]).read_text(encoding="utf-8")) if p["mission"].endswith(".json") else None
    if mission is None:
        import yaml
        mission = yaml.safe_load((root / p["mission"]).read_text(encoding="utf-8"))
    conditions = {
        "library": cfg["aero"]["active"] == "F8D2000B",
        "full_candidates": p.get("candidate_mode") == "all",
        "certified_chain": cfg["guidance"]["kind"] == "chain" and cfg["chain"]["true_ocp_fallback"],
        "duration": cfg["mission"]["duration_s"] == 1200 and mission["duration_s"] == 1200,
        "inner_clock": cfg["mission"]["decision_s"] == 12 and cfg["execution"]["update_s"] == 3,
        "integration": cfg["mission"]["inner_dt_s"] == 0.5 and p["ocp"]["audit_dt_s"] == 0.1,
        "transition": cfg["execution"]["morph"]["transition_s"] == 8 and p["transition"]["duration_s"] == 8,
        "actions": len(p["cl_actions"]) == 19 and len(cfg["actions"]["cl_levels"]) == 5 and len(cfg["actions"]["morph_levels"]) == 6,
        "hit": cfg["hit"] == {"range_km": 5.0, "speed_mps": 25.0},
        "reward": cfg["reward"]["violation"] == -4.0,
        "macro": cfg["macro"]["duration_s"] in (24.0, 48.0, 96.0),
        "continuation": cfg["v4r"]["label_continuation"] == "one_macro_then_frozen_parent",
        "ensemble": cfg["v4r"]["ensemble_members"] == 5,
    }
    failed = [name for name, okay in conditions.items() if not okay]
    if failed:
        raise ValueError("V4R full contract failed: " + ", ".join(failed))
    for morph in (False, True):
        manifest_json(cfg, morph)
    if cfg["v4r"]["max_api_rounds"] < cfg["v4r"]["pilot_rounds"]:
        raise ValueError("Pilot rounds exceed the full per-seed round limit")
    if is_day(cfg):
        validate_day(cfg)
    elif len(cfg["v4r"]["training_seeds"]) != 5 or len(set(cfg["v4r"]["training_seeds"])) != 5:
        raise ValueError("V4R requires five distinct full policy training seeds")


def region(cfg: dict) -> dict:
    p = (config.ROOT / cfg["v4r"]["region_file"]).resolve()
    if not p.is_relative_to(config.ROOT) or not p.is_file():
        raise FileNotFoundError("Frozen empirical target region missing")
    return json.loads(p.read_text(encoding="utf-8"))


def _inside_batch(polygon, points):
    polygon = np.asarray(polygon, float)
    nxt = np.roll(polygon, -1, axis=0)
    cross = ((nxt[:, 0] - polygon[:, 0])[None, :] *
             (points[:, 1, None] - polygon[:, 1][None, :]) -
             (nxt[:, 1] - polygon[:, 1])[None, :] *
             (points[:, 0, None] - polygon[:, 0][None, :]))
    return np.all(cross >= -1e-9, axis=1)


def _target(seed: int, stratum: str, name: str, r: dict, cfg: dict) -> Target:
    """Same seeded rejection rule as region.v2_target, batched without skipping draws."""
    whole, fixed = np.asarray(r["region"], float), np.asarray(r["fixed_hull"], float)
    lower, upper = whole.min(axis=0), whole.max(axis=0)
    rng = np.random.default_rng([int(seed), 23, int(stratum == "F"), 0])
    limit = cfg['v4r']['hitguard']['target_max_draws'] if is_hitguard(cfg) else 200000
    for count in range(0, limit, 4096):
        samples = rng.uniform(lower, upper, size=(min(4096, limit-count), 2))
        accepted = _inside_batch(whole, samples) & (_inside_batch(fixed, samples) == (stratum == "F"))
        for p in samples[accepted]:
            if edge_depth(p, r, cfg) >= float(cfg["targets"]["v2"]["margin"]):
                return Target(name, round(float(p[0]), 3), round(float(p[1]), 3))
    raise RuntimeError(f'no v2 target found: seed={seed}, stratum={stratum}, draws={limit}')


def split_cases(cfg: dict, split: str) -> list[dict]:
    if split not in SPLIT_NAMES:
        raise ValueError("Unknown V4R split")
    lo, hi = cfg["v4r"]["splits"][split]
    r = region(cfg)
    level = cfg["disturbance"]["main_level"]
    cases = []
    for seed in range(int(lo), int(hi) + 1):
        sc = scenario(level, seed, cfg)
        for stratum in ("F", "M"):
            target = _target(seed, stratum, f"{split}_{seed}_{STRATA[stratum]}", r, cfg)
            cases.append(dict(case_id=f"{split}_{seed}_{stratum}", scenario_id=f"{level}_{seed}",
                              target_id=target.name, stratum=STRATA[stratum],
                              scenario=asdict(sc), target=asdict(target)))
    return cases


def split_manifest(cfg: dict) -> dict:
    splits = {name: split_cases(cfg, name) for name in SPLIT_NAMES}
    seeds = {name: {case["scenario"]["seed"] for case in cases} for name, cases in splits.items()}
    for i, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[i + 1:]:
            if seeds[left] & seeds[right]:
                raise ValueError(f"V4R scenario split overlap: {left}/{right}")
    manifest = dict(schema="v4r-splits/1", splits=splits, region_sha256=content_hash(region(cfg)),
                    strata=list(STRATA.values()), stratum_weight_each=0.5,
                    hit_tolerance=dict(cfg["hit"]))
    manifest["sha256"] = content_hash(manifest)
    return manifest


def expected_work(cfg: dict) -> dict:
    if is_day(cfg):
        validate_day(cfg)
        return workload(cfg)
    n = int(cfg["v4r"]["scenarios_per_batch"])
    groups = int(cfg["v4r"]["macro_time_groups"])
    rounds = int(cfg["v4r"]["max_api_rounds"])
    seeds = len(cfg["v4r"]["training_seeds"])
    if cfg["macro"]["duration_s"] != 48 or groups != 5:
        raise ValueError("The main 25-boundary/5-group cost formula needs the frozen 48 s protocol")
    return dict(macro_boundaries=25, actions_morph=31, actions_fixed=6,
                states_per_batch_max=n * groups,
                alternative_suffixes_per_batch_morph=n * groups * 30,
                alternative_suffixes_per_batch_fixed=n * groups * 5,
                maximum_alternative_suffixes=seeds * rounds * n * groups * (30 + 5),
                note="Upper bound excludes prefixes, baselines, acceptance and independent test flights")


def actor_contract(cfg: dict) -> dict:
    return dict(schema="v4r-actor-contract/1", observation=[list(row) for row in names_units(cfg)],
                action_morph=manifest_json(cfg, True), action_fixed=manifest_json(cfg, False),
                reward=cfg["reward"], macro=cfg["macro"],
                continuation=cfg["v4r"]["label_continuation"])
