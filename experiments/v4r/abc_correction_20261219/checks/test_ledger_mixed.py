"""Recompute reference support from every B1 row without the producer's binning shortcut."""

from pathlib import Path
import csv
from collections import Counter
import numpy as np


def test_B1_membership_for_every_non_M_task():
    path = Path(__file__).resolve().parents[1] / "inputs"
    with (path / "B1_inventory.csv").open(encoding="utf-8-sig") as f:
        source = [
            (int(z["seed"]), float(z["D_km"]), float(z["V_mps"]))
            for z in csv.DictReader(f)
            if z["status"] == "END"
            and int(z["committed_steps"]) == 400
            and z["physical_violation"] == "False"
            and 1500 <= float(z["D_km"]) <= 2700
            and 1050 <= float(z["V_mps"]) <= 1850
        ]
    assert len(source) == 700
    src = np.array(source)
    with (path / "mixed.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(z["D"], z["V"]) for z in rows}) == 24020
    pairs = Counter(z["seed"] for z in rows)
    assert set(pairs.values()) == {2}
    for z in rows:
        if z["band"] in ("M", "F"):
            continue
        ok = (np.abs(src[:, 1] - float(z["D"])) <= 5) & (np.abs(src[:, 2] - float(z["V"])) <= 25)
        count = len(np.unique(src[ok, 0]))
        assert z["band"] == "CBA"[min(count, 2)]
