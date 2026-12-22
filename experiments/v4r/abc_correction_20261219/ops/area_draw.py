"""Freeze pilot target coordinates once. Run with LABEL_SRC set and Python -B."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE.parent / "return_study_20261221"))
import run  # Installs the frozen solver and study paths before loading their modules.
import numpy as np
from app import l2_panels as old
from l2support.audit import BUILD, CF, P, co, digest, encode, ok, sha
from l2support.design import bands, exclusion, scalar_compatibility, scopes

DRAW = 2026122201
SEEDS = (45220000, 45229999)
# Number of old non-fit blocks reserved per new role, then number of new coordinates.
PLAN = {"hold": (12, 10), "dev": (29, 30), "gate1": (80, 120), "gate2": (80, 120)}
I = BASE / "inputs"
OUTPUT = I / "area_targets.json"


def cell(d, v):
    return int((d - 1500) // 10), int((v - 1050) // 50)


def target(key, d, v, band, count):
    return dict(key=key, D=float(d), V=float(v), band=band, support=int(count))


def inputs(domain):
    for name, expected in (("l2_SEAL.json", old.SEAL), ("l2_tasks.csv", old.TASKS),
                           ("l2_gates.json", old.GATES)):
        ok(sha((I / name).read_bytes()) == expected, "changed " + name)
    seal = json.loads((I / "l2_SEAL.json").read_bytes())
    gates = json.loads((I / "l2_gates.json").read_bytes())
    ok(seal["protocol"] == digest(P) and sorted(BUILD) == seal["fit_fields"]
       and gates["design"] == seal["targets"], "inconsistent L2 sources")
    raw = (domain / "original" / "flights.jsonl").read_bytes()
    ok(sha(raw) == gates["source"], "reference archive changed")
    entries = []
    for line in raw.splitlines():
        z = json.loads(line)
        if z["seed"] in BUILD and 0 <= z["k"] < 24:
            z["subset"] = ("A", "B1")[z["k"] // 12]
            entries.append(z)
    refs = scopes(entries)
    ok(len(entries) == 1920 and len(refs) == 1167 and {z["seed"] for z in refs} == BUILD
       and all(z["status"] == "END" and z["t_end"] == 1200 and z["committed_steps"] == 400
               and not z["physical_violation"] and z["min_margin"] >= -1e-7 for z in refs),
       "reference population")
    layers, masks = bands(refs)
    support = layers["union"]
    allowed, threshold = scalar_compatibility()
    blocked, seen = exclusion()
    train, eligible, occupied = {}, set(), set()
    with (I / "l2_tasks.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            d, v = float(r["D_km"]), float(r["V_mps"])
            seen.add((d, v))
            blocked.add(int(r["seed"]))
            if r["split"] == "fit":
                occupied.add(cell(d, v))
                key = r["target_id"]
                point = target(key, d, v, r["band"], support[int(d-1500), int(v-1050)])
                ok(train.setdefault(key, point) == point, "inconsistent repeated target")
            else:
                ok(r["split"] in ("holdout", "development"), "unknown previous split")
                eligible.add(cell(d, v))
    ok(len(train) == 150 and len(occupied) == 123 and len(eligible) == 201
       and eligible.isdisjoint(occupied), "unexpected allocation")
    for panel in gates["gate"]:
        for seed, a, b in panel:
            blocked.add(seed)
            for _, d, v in (a, b):
                ok(cell(d, v) not in eligible | occupied, "previous gate block reused")
                seen.add((d, v))
    ok(blocked.isdisjoint(range(SEEDS[0], SEEDS[1]+1)), "pilot scenario collision")
    metadata = dict(flights_sha256=sha(raw), tasks_sha256=old.TASKS, gates_sha256=old.GATES,
                    seal_sha256=old.SEAL, design_fields=sorted(BUILD), reference_count=len(refs),
                    scalar=threshold, excluded_coordinate_count=len(seen),
                    scenario_range_inclusive=list(SEEDS), excluded_seed_count=len(blocked),
                    excluded_seed_sha256=digest(sorted(blocked)), scenario_collisions=0,
                    exclusion="l2support.design.exclusion() plus L2 task and gate manifests",
                    validation_range=CF["seeds"]["validation"], test_range=co.P["test_scenario_range"],
                    v4r_splits=CF["v4r"]["splits"])
    return list(train.values()), sorted(eligible), masks, support, allowed, seen, refs, metadata


def sample(role, size, blocks, masks, support, allowed, seen, rng):
    # The block split is final before sampling any coordinate or calculating an outcome.
    pool = {b: defaultdict(list) for b in P["bands"]}
    for i, j in blocks:
        a, b = 10*i, 50*j
        for band, mask in masks.items():
            eligible = mask[a:a+10, b:b+50] & allowed[None, b:b+50]
            for di, dj in np.argwhere(eligible):
                x, y = a + int(di), b + int(dj)
                d, v = 1500.5 + x, 1050.5 + y
                if (d, v) not in seen:
                    pool[band][i, j].append(target("", d, v, band, support[x, y]))
    counts = {band: sum(map(len, bins.values())) for band, bins in pool.items()}
    slots = [[], []]
    for band, quota in zip(P["bands"], P["quotas"], strict=True):
        bins = pool[band]
        for group in bins.values():
            rng.shuffle(group)
        selected = []
        used = Counter()
        n = size * quota // 10
        while len(selected) < n:
            rich = role == "dev" and band == "core" and len(selected) < 8
            choices = {}
            for block, group in bins.items():
                for k in range(len(group)-1, -1, -1):
                    if not rich or (group[k]["support"] >= 3 and group[k]["V"] >= 1100):
                        choices[block] = k
                        break
            ok(choices, f"insufficient {role} {band} cells")
            low = min(used[z] for z in choices)
            keys = [z for z in choices if used[z] == low]
            key = keys[int(rng.integers(len(keys)))]
            selected.append(bins[key].pop(choices[key]))
            used[key] += 1
        rng.shuffle(selected)
        first = int(len(slots[1]) < len(slots[0]))
        for j, point in enumerate(selected):
            slots[(j+first) % 2].append(point)
    for group in slots:
        rng.shuffle(group)
    result = [z for pair in zip(*slots, strict=True) for z in pair]
    for j, z in enumerate(result):
        z["key"] = f"area_{role}_{j:03d}"
    return result, counts


def validate(groups, refs, seen):
    points, identifiers, blocks, strong, overlaps = set(), set(), {}, {}, {}
    x, y, seeds, stages = [np.array([r[k] for r in refs])
                            for k in ("D_km", "V_mps", "seed", "subset")]
    for role, rows in groups.items():
        n = 150 if role == "train" else PLAN[role][1]
        quota = dict(zip(P["bands"], [n*6//10, n*3//10, n//10], strict=True))
        ok(len(rows) == n and Counter(z["band"] for z in rows) == quota, "strata " + role)
        if role.startswith("gate"):
            for slot in (0, 1):
                ok(Counter(z["band"] for z in rows[slot::2]) == dict(core=36, edge=18, explore=6),
                   "gate slot quotas")
        strong[role] = sum(z["band"] == "core" and z["support"] >= 3 and z["V"] >= 1100
                           for z in rows)
        blocks[role] = set()
        for z in rows:
            d, v = z["D"], z["V"]
            ok((d, v) not in points and z["key"] not in identifiers
               and (role == "train" or (d, v) not in seen), "reused target")
            points.add((d, v))
            identifiers.add(z["key"])
            blocks[role].add(cell(d, v))
            u, w = abs(x-d), abs(y-v)
            hit = (u <= 5) & (w <= 25)
            count = len(set(seeds[hit]))
            label = "core" if count >= 2 and len(set(stages[hit])) == 2 else "edge" if count else "explore"
            ok(count == z["support"] and label == z["band"] and ((u <= 10) & (w <= 50)).any(),
               "incorrect direct support")
    ok(strong["dev"] >= 8, "development core quota")
    for a, b in combinations(groups, 2):
        ok(blocks[a].isdisjoint(blocks[b]), "cross-role spatial block")
        overlaps[a + "/" + b] = sum(abs(p["D"]-q["D"]) <= 10 and abs(p["V"]-q["V"]) <= 50
                                    for p in groups[a] for q in groups[b])
    return dict(strong_core_counts=strong, used_blocks={k: len(v) for k, v in blocks.items()},
                intersecting_tolerance_pairs=overlaps)


def build(domain):
    train, blocks, masks, support, allowed, seen, refs, protocol = inputs(domain)
    rng = np.random.default_rng(DRAW)
    rng.shuffle(blocks)
    groups = dict(train=train)
    frame = {}
    for role, (num, size) in PLAN.items():
        subset, blocks = blocks[:num], blocks[num:]
        groups[role], counts = sample(role, size, subset, masks, support, allowed, seen, rng)
        frame[role] = dict(assigned_blocks=num, cells=counts, selected=size)
    ok(not blocks, "unused allocation")
    protocol.update(validate(groups, refs, seen))
    protocol.update(
        schema="area-pilot-targets-v1", rng= DRAW, numpy=np.__version__, frame=frame,
        generator_sha256=sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        source="40 frozen L2 design fields, A+B1 only. Count distinct fields across both modes.",
        train="Retain the 150 original fit coordinates and keys. Assign fresh disturbances later.",
        grid="1 km by 1 m/s centers in the original window with the original scalar compatibility.",
        allocation="Shuffle sorted old holdout and development occupied blocks once. Allocate in "
                   "hold, dev, gate1, gate2 order. Exclude prior fit and gate blocks and all known "
                   "exact coordinates for new targets. Adjacent tolerance rectangles may intersect.",
        block_origin=[1500, 1050], block_width=[10, 50], half_width=P["half_width"],
        strata=P["definition"], proportions=dict(core=0.6, edge=0.3, explore=0.1),
        sampling="Within each role and band draw randomly from the least-used eligible blocks. "
                 "Reserve eight dev core targets with support >= 3 and V >= 1100 first. "
                 "Shuffle each band, alternate slots, shuffle slots separately and interleave.",
        formal_test=False, policy_scores_used=False, scenario_assignment="deferred")
    return dict(train=train, hold=groups["hold"], dev=groups["dev"],
                gates=[groups["gate1"], groups["gate2"]], protocol=protocol)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("domain", type=Path, nargs="?", default=BASE.parents[3] / "l2_domain_20261221")
    cli.add_argument("--check", action="store_true", help="Reproduce and compare without writing.")
    args = cli.parse_args()
    obj = build(args.domain)
    data = encode(obj)
    if args.check or OUTPUT.exists():
        ok(OUTPUT.read_bytes() == data, "existing pilot manifest differs")
    else:
        with OUTPUT.open("xb") as out:
            out.write(data)
    print(sha(data), obj["protocol"]["used_blocks"], obj["protocol"]["strong_core_counts"])
