"""Validate the 84 archived field digests and quantify cross-platform differences."""
import argparse
import gzip
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from target_rl.scenario import Scenario, density_field
from experiments.v4r.teacher_pairs32_20261216.protocol import check, read, dump

ARCHIVE = "ef649f8dcc58a1fbc578cb7062ee864a2ac3319fb7dec4a8fd55afadf04d9792"


def compare(manifest, archive):
    check(len(manifest["tasks"]) == 368, "bad task count")
    check(hashlib.sha256(archive).hexdigest() == ARCHIVE, "cloud file digest")
    profiles = json.loads(gzip.decompress(archive))
    check(set(profiles) == {t["field"] for t in manifest["tasks"].values()}, "profile coverage")
    records = {}
    mismatches = 0
    for t in manifest["tasks"].values():
        sc = Scenario(**t["case"]["scenario"])
        key = t["field"]
        seed, grid, values = profiles[key]
        data = np.asarray([grid, values], dtype="<f8")
        check(seed == sc.seed and hashlib.sha256(data.tobytes()).hexdigest() == key, "wrong field")
        u, v = density_field(sc, manifest["config"])
        native = np.asarray([u, v], dtype="<f8")
        check(data.shape == native.shape and np.array_equal(data[0], u), "different grid")
        check(np.isfinite(native).all() and (v > 0).all() and (data[1] > 0).all(), "bad ratios")
        mismatches += int(not np.array_equal(data[1], v))
        diff = np.abs(data[1] - v)
        row = dict(seed=seed, points=len(v), different=int(np.count_nonzero(diff)),
                   max_absolute=float(diff.max()), max_relative=float((diff / data[1]).max()),
                   max_ulp=int(np.abs(data[1].view("<i8") - native[1].view("<i8")).max()))
        check(records.setdefault(key, row) == row, "inconsistent repeat")
    check(len(records) == len({r["seed"] for r in records.values()}) == 84, "seed count")
    return dict(id=manifest["id"], archive=ARCHIVE, profiles=len(records),
                points=sum(r["points"] for r in records.values()),
                different=sum(r["different"] for r in records.values()),
                task_mismatches=mismatches, same_grid=True,
                **{k:max(r[k] for r in records.values()) for k in ("max_absolute","max_relative","max_ulp")},
                detail=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("review", type=Path)
    args = p.parse_args()
    m = read(args.manifest)
    review = read(args.review / "summary.json")
    check(hashlib.sha256(dump({k:v for k,v in m.items() if k != "id"})).hexdigest()
          == m["id"] == review["id"], "manifest identity")
    result = compare(m, args.archive.read_bytes())
    (args.review / "field_check.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    with (args.review / "one_factor240.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    speeds = {}
    for row in rows:
        if row["factor"] != "speed":
            continue
        t = m["tasks"][row["job"]]
        base = m["tasks"][t["original"]]
        old = base["case"]["scenario"]["dv"]
        new = t["case"]["scenario"]["dv"]
        check(t["arm"] == row["arm"] and t["factor"] == "speed" and
              row["original_case"] == base["case"]["case_id"] and
              row["hit"] in ("True", "False"), "speed identity")
        speeds[row["job"]] = dict(job=row["job"], pair=t["pair"], arm=t["arm"], case=row["original_case"],
                                  base_dv=old, exchanged_dv=new, difference=new-old, hit=row["hit"])
    check(len(speeds) == 48 and len({(q["arm"],q["pair"]) for q in speeds.values()}) == 48, "speed coverage")
    with (args.review / "speed_direction48.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=next(iter(speeds.values())).keys())
        w.writeheader()
        w.writerows(speeds.values())
    print({k:v for k,v in result.items() if k != "detail"})
