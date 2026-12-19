"""Generate the prospective two-target panels without reading trained models or trajectories."""

import collections
import csv
import io
import sys
from pathlib import Path
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(os.environ["LABEL_SRC"]) / "src"), os.environ["LABEL_SRC"]]
from target_rl.v4r import paired_design
from target_rl.v4r.contracts import _inside_batch, region
from app.contract import CFG, check, file_sha256
from app.cohorts import LOCKED

I = ROOT / "inputs"
SALT = 2026121901


def support_table():
    path = I / "B1_inventory.csv"
    check(file_sha256(path) == LOCKED[path.name], "B1 inventory changed")
    bins = collections.defaultdict(list)
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["reference"] == "inside":
                d, v = float(row["D_km"]), float(row["V_mps"])
                bins[int(d // 10)].append((d, v, int(row["seed"])))
    return bins


def band(x, y, bins):
    bucket = int(x // 10)
    ids = {
        s
        for j in range(bucket - 1, bucket + 2)
        for d, v, s in bins[j]
        if abs(d - x) <= 5 and abs(v - y) <= 25
    }
    return "CBA"[min(len(ids), 2)]


def draw(start, n, counts, bins, seen):
    """M as in paired-cells-v1. The other draw is outside M and keeps reference-count strata."""
    rng = np.random.default_rng([SALT, start])
    r = region(CFG)
    points = paired_design._draw(CFG, start)["M"]
    queue = [p for p in points if p not in seen]
    check(len(queue) >= n, "insufficient unused M targets")
    morph = [queue[j] for j in rng.permutation(len(queue))[:n]]
    candidates = rng.uniform([1500.0, 1050.0], [2700.0, 1850.0], size=(20000, 2)).round(6)
    mask = _inside_batch(r["morph_hull"], candidates) & ~_inside_batch(r["fixed_hull"], candidates)
    mixed = []
    left = dict(zip("ABC", counts, strict=True))
    for d, v in candidates[~mask]:
        point = (float(d), float(v))
        if point in seen:
            continue
        k = band(*point, bins)
        if left[k]:
            left[k] -= 1
            mixed.append((k, *point))
            seen.add(point)
        if not any(left.values()):
            break
    check(len(mixed) == n and not any(left.values()), "insufficient ABC candidates")
    seen.update(morph)
    for j, i in enumerate(rng.permutation(n)):
        yield start + j, ("M", *morph[j]), mixed[i]


def build():
    import json

    seen = set()
    for name in ("legacy_dev.json", "legacy_train.json"):
        check(file_sha256(I / name) == LOCKED[name], "legacy targets")
        for c in json.loads((I / name).read_bytes()):
            seen.add((c["target"]["range_km"], c["target"]["speed_mps"]))
    # No reuse of any historical ABC task coordinates, including gates.
    for name in ("selection.csv", "fresh.csv"):
        check(file_sha256(I / name) == LOCKED[name], "ABC targets")
        with (I / name).open(encoding="utf8") as f:
            seen.update((float(x["range_km"]), float(x["speed_mps"])) for x in csv.DictReader(f))
    bins = support_table()
    text = io.StringIO(newline="")
    w = csv.writer(text, lineterminator="\n")
    w.writerow(("role", "seed", "slot", "band", "D", "V"))
    jobs = [("fit", 41000000, 300, (150, 90, 60)), ("holdout", 41000300, 100, (50, 30, 20))]
    jobs += [(f"gate{j:02d}", 41100000 + 400 * (j - 2), 400, (200, 120, 80)) for j in range(2, 31)]
    jobs += [
        ("smoke_fit", 41900000, 3, (1, 1, 1)),
        ("smoke_holdout", 41900003, 1, (1, 0, 0)),
        ("smoke_gate02", 41900100, 2, (1, 1, 0)),
        ("smoke_gate03", 41900200, 2, (1, 1, 0)),
    ]
    for name, start, n, counts in jobs:
        for sid, x, y in draw(start, n, counts, bins, seen):
            w.writerow((name, sid, 0, *x))
            w.writerow((name, sid, 1, *y))
    # Separate pilot development subset, drawn without outcomes from another L2 block.
    points = paired_design._draw(CFG, 41900300)
    for j in range(2):
        for slot, k in enumerate("MF"):
            x = points[k][j]
            check(x not in seen, "smoke target collision")
            seen.add(x)
            w.writerow(("smoke_development", 41900300 + j, slot, k, *x))
    return text.getvalue().encode()


if __name__ == "__main__":
    raw = build()
    path = I / "mixed.csv"
    if path.exists():
        check(path.read_bytes() == raw, "refuse to replace mixed panels")
    else:
        with path.open("xb") as f:
            f.write(raw)
    print("MIXED", file_sha256(path), len(raw.splitlines()) - 1)
