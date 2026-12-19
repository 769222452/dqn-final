"""Full brute-force verification independent of the spatial indexing sampler."""

from pathlib import Path
from collections import Counter
import csv

D = Path(__file__).resolve().parents[1]


def load(name):
    with (D / "inputs" / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


ref = load("B1_inventory.csv")
points = []
for row in ref:
    if row["status"] != "END":
        continue
    assert (
        int(row["committed_steps"]) == 400
        and float(row["t_end"]) == 1200
        and row["physical_violation"] == "False"
    )
    d, v = float(row["D_km"]), float(row["V_mps"])
    if 1500 <= d <= 2700 and 1050 <= v <= 1850:
        points.append((d, v, row["seed"], row["mode"]))
assert (
    Counter(x[3] for x in points) == {"fixed": 500, "morph": 200}
    and len(set(x[2] for x in points)) == 60
)
rows = load("selection.csv") + load("fresh.csv")
seen = set()
scenes = Counter()
quota = Counter()
for r in rows:
    a, b = float(r["range_km"]), float(r["speed_mps"])
    assert (a, b) not in seen and 1500 < a < 2700 and 1050 < b < 1850
    seen.add((a, b))
    matches = [(s, arm) for x, y, s, arm in points if abs(x - a) <= 5 and abs(y - b) <= 25]
    n = len({s for s, m in matches})
    assert (
        n == int(r["reference_scenes"])
        and ("A" if n > 1 else "B" if n == 1 else "C") == r["support_band"]
    )
    assert ("+".join(sorted({m for s, m in matches})) or "none") == r["reference_arms"]
    quota[r["panel"], r["slot"], r["support_band"]] += 1
    scenes[r["scene"]] += 1
assert len(seen) == 42200 and len(scenes) == 21100 and set(scenes.values()) == {2}
assert len(quota) == 61 * 2 * 3
for k in (
    ["fit", "holdout", "development"]
    + [f"gate{i:02d}" for i in range(2, 31)]
    + [f"fresh{i:02d}" for i in range(1, 30)]
):
    n = 30 if k.startswith("fresh") else {"fit": 30, "holdout": 10}.get(k, 40)
    for slot in "01":
        assert [quota[k, slot, l] for l in "ABC"] == [n * 5, n * 3, n * 2]
print(
    "PASS 42200 unique coordinates, 21100 unique scenes, 61 panels, both slots, brute-force support across 700 records"
)
