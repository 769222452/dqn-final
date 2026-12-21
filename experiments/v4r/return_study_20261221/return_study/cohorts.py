"""Precommitted paired L2 cohorts for the return study. No policy outcomes or test.

Slot 0 uses the original paired-cells-v1 M sampler. Slot 1 stratifies the
remainder of the target window by historical hull membership (F, X) and B1
support (A, B, C). No coordinate is removed based on a policy's success.
All annotations are for analysis and must stay out of the learner inputs.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from app import cohorts as historical
from app import paired_evidence as audit
from app.balanced import MIXED
from app.contract import CFG, P, ROOT, RULES, check, encode, file_sha256, read, sha, teacher_model
from target_rl.scenario import scenario
from target_rl.v4r import paired_design
from target_rl.v4r.contracts import _inside_batch, region

NAME = "return-pairs-L2-v1"
SALT = 2026122101
ROLES = ("fit", "holdout", "dev", "gate")
SIZES = {"full": (300, 100, 400, 400), "smoke": (10, 10, 10, 10)}
START = {"full": 42_000_000, "smoke": 42_900_000}
REGION_SHA256 = "40518f6d2ee3c9cc8a381599e31f784f3a7afc9a70cac9b1d40fa7e1439fde0e"
FROZEN = {
    "full": "b4ac7a1417177a397ce27ace05b371a4c50de32680f4337691f233bfae59038f",
    "smoke": "0a3f95a7be56e028ef440fe4ec2cb5b7d827ceb17b0df3117ba94e2c9e8b347d",
}


def _inputs():
    check(sha(encode(CFG)) == RULES["config"], "changed execution configuration")
    check(file_sha256(ROOT / CFG["v4r"]["region_file"]) == REGION_SHA256,
          "changed historical hulls")
    check(file_sha256(ROOT / P["teacher_model"]) == RULES["teacher_file"],
          "changed source of excluded teacher seeds")
    for name in ("selection.csv", "fresh.csv", "legacy_train.json", "legacy_dev.json",
                 "B1_inventory.csv", "mixed.csv"):
        digest = MIXED if name == "mixed.csv" else historical.LOCKED[name]
        check(file_sha256(historical.I / name) == digest, "changed sampling input " + name)


def _rows(name):
    with (historical.I / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def _archive():
    """Exclude the training, development, gate and diagnostic manifests, never open test."""
    seen = set()
    blocked = {int(key.rsplit("_", 2)[1]) for key in teacher_model()["fit_cases"]}
    for name in ("legacy_dev.json", "legacy_train.json"):
        for c in read(historical.I / name):
            seen.add((c["target"]["range_km"], c["target"]["speed_mps"]))
            blocked.add(c["scenario"]["seed"])
    for name in ("selection.csv", "fresh.csv", "mixed.csv"):
        for z in _rows(name):
            if name == "mixed.csv":
                seen.add((float(z["D"]), float(z["V"])))
                blocked.add(int(z["seed"]))
            else:
                seen.add((float(z["range_km"]), float(z["speed_mps"])))
                blocked.add(int(z["scene"]))
    # Historic paired-cell training streams and the old 8x8 diagnostic.
    for start, _ in paired_design.TRAIN.values():
        coords = paired_design._draw(CFG, start)
        for label in ("F", "M"):
            seen.update(coords[label])
    cross = paired_design._draw(CFG, 16_121_620)
    for label in ("F", "M"):
        seen.update(cross[label][:4])
    blocked.update(range(16_121_640, 16_121_648))
    bins = defaultdict(list)
    for z in _rows("B1_inventory.csv"):
        sid = int(z["seed"])
        blocked.add(sid)
        if z["reference"] == "inside":
            d, v = float(z["D_km"]), float(z["V_mps"])
            bins[int(d // 10)].append((d, v, sid))
            seen.add((d, v))
    return blocked, seen, bins


def _support(d, v, bins):
    k = int(d // 10)
    ids = {sid for j in (k-1, k, k+1) for x, y, sid in bins.get(j, ())
           if abs(x-d) <= 5 and abs(y-v) <= 25}
    return "CBA"[min(2, len(ids))], len(ids)


def _quota(n):
    # Per 100 scenarios preserve the original total 50 A / 30 B / 20 C.
    # Smoke uses integer rounding while retaining all six non-M strata.
    unit = (3, 2, 1, 2, 1, 1) if n == 10 else (30, 18, 12, 20, 12, 8)
    return {k: x * max(1, n // 100)
            for k, x in zip(("FA", "FB", "FC", "XA", "XB", "XC"), unit, strict=True)}


def _corner(d, v):
    return ("S" if d < 2000 else "L" if d >= 2200 else "I") + (
            "l" if v < 1200 else "h" if v >= 1400 else "i")


def _secondary(rng, n, geom, seen, bins):
    """Reserve both ends of the window, then fill remaining slots in draw order."""
    quota = _quota(n)
    u = max(1, n // 100)
    required = Counter({("FA","Sl"): u, ("FA","Lh"): u, ("XA","Sl"): u,
                        ("XB","Lh"): u, ("XC","Sh"): u})
    if n != 10:
        required.update({("XC","Sl"): u, ("XC","Ll"): u, ("XC","Lh"): u})
    free = Counter(quota)
    for (k, _), number in required.items():
        free[k] -= number
    out = []
    # No fallback to easier strata if a quota cannot be filled.
    for _ in range(16):
        xy = rng.uniform([1500., 1050.], [2700., 1850.], size=(4096, 2)).round(3)
        f = _inside_batch(geom["fixed_hull"], xy)
        m = _inside_batch(geom["morph_hull"], xy)
        for j in np.flatnonzero(f | ~m):
            d, v = map(float, xy[j])
            if (d, v) in seen:
                continue
            label, count = _support(d, v, bins)
            area = "F" if f[j] else "X"
            key = area + label
            corner = key, _corner(d, v)
            if required[corner] > 0:
                required[corner] -= 1
            elif free[key] > 0:
                free[key] -= 1
            else:
                continue
            seen.add((d, v))
            out.append((d, v, area, label, count))
            if len(out) == n:
                check(not any(required.values()) and not any(free.values()), "unfinished quotas")
                return [out[i] for i in rng.permutation(n)]
    raise ValueError(f"insufficient distinct panel targets: {dict(free)}, {dict(required)}")


def _case(split, seed, slot, coord):
    d, v, area, label, count = coord
    key = f"rt17_{split}_{seed}_{slot}"
    return dict(case_id=key, scenario_id=f"L2_{seed}", target_id=key,
                scenario=asdict(scenario("L2", seed, CFG)),
                target=dict(name=key, range_km=d, speed_mps=v),
                split=split, stream=17, slot=slot, area=area,
                support_band="M" if area == "M" else label,
                b1_band=label, reference_scenes=count)


@lru_cache(maxsize=2)
def _frozen_bytes(profile):
    blocked, seen, bins = _archive()
    protected = [*CFG["v4r"]["splits"].values(), P["test_scenario_range"],
                 *paired_design.TRAIN.values(), paired_design.DEV, (1_000_000, 1_200_399),
                 *(v for k,v in CFG["seeds"].items() if k != "training_runs")]
    panels = {}
    geom = region(CFG)
    for j, (role, n) in enumerate(zip(ROLES, SIZES[profile], strict=True)):
        start = START[profile] + 1000 * j
        check(all(start+n-1 < a or b < start for a,b in protected), "reserved split overlap")
        rng = np.random.default_rng([SALT, start])
        pool = paired_design._draw(CFG, start)["M"]
        chosen = [pool[i] for i in rng.permutation(len(pool))[:n]]
        pts = np.asarray(chosen)
        check(len(chosen)==n and _inside_batch(geom["morph_hull"], pts).all()
              and not _inside_batch(geom["fixed_hull"], pts).any(), "invalid M draw")
        for point in chosen:
            check(point not in seen, "historical or repeated target")
            seen.add(point)
        second = _secondary(rng, n, geom, seen, bins)
        cases = []
        for sid, ((d,v), other) in enumerate(zip(chosen, second, strict=True), start=start):
            check(sid not in blocked, "repeated or historical L2 seed")
            blocked.add(sid)
            cases.extend((_case(role, sid, 0, (d, v, "M", *_support(d, v, bins))),
                          _case(role, sid, 1, other)))
        audit.validate_manifest(cases, ["check"])
        check(Counter(c["area"]+c["b1_band"] for c in cases[1::2]) == _quota(n),
              "stratum count mismatch")
        panels[role] = cases
    return encode(panels)


def _expected(profile):
    check(type(profile) is str and profile in SIZES, "unknown study profile")
    _inputs()
    raw = _frozen_bytes(profile)
    check(sha(raw) == FROZEN[profile], "panel reconstruction differs from frozen design")
    return raw


def make(profile="smoke"):
    """Fresh copy of the frozen design. Never expose a mutable, cached panel."""
    return json.loads(_expected(profile))


def validate(panels, profile="smoke"):
    """Content, order and numeric types must reproduce the complete frozen panel."""
    expected = _expected(profile)
    check(type(panels) is dict and all(type(v) is list for v in panels.values())
          and encode(panels) == expected, "cohort identity mismatch")
    return panels
