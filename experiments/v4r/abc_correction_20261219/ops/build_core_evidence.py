"""Reproduce the training-only, two-batch R0 screen. Set LABEL_SRC before running."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import launch  # Configure imports for the frozen driver. No simulation is run.
from app import area_design
from app.contract import check, encode


OUTPUT = BASE / "inputs/core_history.json"
TARGETS = "c97ba42c3041f8e9bede761524e27314b9b9eaaed90c9578c7fe5570137b0a6d"
OLD = "paired_l2_ops/L2_witness_R00-R04_dev01-04.csv"
OLD_SHA = "fb9f8f6483220b48eb3f4fd5a82ed5655551ce0727a5205873c0e3412efde3f6"
NEW = "curriculum_ops/verified_39752422/grow/morph/round_00/flights.jsonl"
NEW_SHA = "f2cd58f31d1359547dc52a6d3e2f60cfeffea7b9b09da6c026d84696eb04b3da"
TEACHER = "b184be53c83a1b6bac61a7d4d8d68b240913cb302ff616d40f43d1fcb4a1abf9"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, digest):
    data = path.read_bytes()
    check(sha(data) == digest, "source changed: " + str(path))
    return data


def example(source, case_id, point, seed, hit, **extra):
    row = dict(source=source, case_id=case_id, key=point["key"], D=point["D"],
               V=point["V"], seed=seed, hit=hit, **extra)
    return dict(**row, input_sha256=sha(encode(row)))


def earlier(raw, points):
    # The original 150-target panel pairs two targets per field. After selecting
    # 30 of its targets, some of their field partners lie outside the subset.
    fit = [r for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))) if r["split"] == "fit"]
    check(len(fit) == len({r["case_id"] for r in fit}) == 600, "old fit denominator")
    check(Counter(int(r["seed"]) for r in fit) == {s: 2 for s in range(44600000, 44600300)},
          "old fit fields")
    rows = []
    for r in fit:
        if r["target_id"] not in points:
            continue
        p = points[r["target_id"]]
        seed = int(r["seed"])
        bit = r["morph_hit_history"][:1]  # Never use student outcomes from the later columns.
        check(r["case_id"] == f"l2d17_fit_{seed}_{r['slot']}" and bit in ("0", "1")
              and (float(r["D_km"]), float(r["V_mps"])) == area_design.key_xy(p), "old R0 row")
        rows.append(example("39738006", r["case_id"], p, seed, bit == "1"))
    return rows


def later(raw, points):
    # Only the first 120 rows are training cases. Do not parse the internal validation tail.
    lines = raw.splitlines()
    check(len(lines) == 160, "grow round_00 denominator")
    by_xy = {area_design.key_xy(x): x for x in points.values()}
    panel = area_design.make_panel(list(points.values()), "fit0")
    rows = []
    for line, case in zip(lines[:120], panel, strict=True):
        r = json.loads(line)
        ctl = r["controller"]
        seed = case["scenario"]["seed"]
        target = case["target"]
        xy = target["range_km"], target["speed_mps"]
        check(r["case_id"] == case["case_id"] and r["level"] == "L2" and r["seed"] == seed
              and (r["target_range_km"], r["target_speed_mps"]) == xy, "grow fit case mismatch")
        check(ctl["morph"] is True and ctl["kind"] == r["method"] == "relabel"
              and ctl["teacher_sha256"] == TEACHER and not ctl.get("policy_sha256")
              and ctl["teacher_cycles"] == ctl["cycles"], "grow row is not R0 teacher")
        check(r["hit"] is (r["failure_category"] == "COMPLETED_HIT"), "invalid hit")
        rows.append(example("39752422", r["case_id"], by_xy[xy], seed, r["hit"],
                            record_sha256=r["record_sha256"]))
    return rows


def build(root):
    pool = json.loads(pinned(BASE / "inputs/area_targets.json", TARGETS))["train"]
    points = {p["key"]: p for p in area_design.initial(pool)}
    check(len(points) == 30, "expected 30 initial targets")
    old = earlier(pinned(root / OLD, OLD_SHA), points)
    new = later(pinned(root / NEW, NEW_SHA), points)
    fields = defaultdict(set)
    hits = dict.fromkeys(points, 0)
    for rows, n in ((old, 108), (new, 60)):
        check(Counter(r["key"] for r in rows) == dict.fromkeys(points, 4), "not four rows per target")
        check(len({r["seed"] for r in rows}) == n, "incorrect field count")
        for r in rows:
            fields[r["key"]].add(r["seed"])
            hits[r["key"]] += int(r["hit"])
    check(len({r["case_id"] for r in old + new}) == 240, "duplicate cases")
    check(not {r["seed"] for r in old}.intersection(r["seed"] for r in new), "batch field overlap")
    check(all(len(fields[k]) == 8 for k in points), "not eight distinct fields per target")
    chosen = sorted(k for k in points if hits[k] >= 7)
    check(len(chosen) == 5, "unexpected historical screen count")
    return dict(chosen=chosen, hits=hits, evidence=old + new, sources={
        "targets": {"path": "inputs/area_targets.json", "sha256": TARGETS,
                    "selection": "area_design.initial(train)"},
        "39738006": {"path": OLD, "sha256": OLD_SHA, "rows": len(old), "fields": 108,
                     "selection": "fit, 30 of 150 targets, morph_hit_history[0] only"},
        "39752422": {"path": NEW, "sha256": NEW_SHA, "rows": len(new), "fields": 60,
                     "selection": "grow morph teacher round_00 rows [0:120] only"},
        "rule": "Training targets with at least 7 of 8 L2 teacher hits. Selection data only.",
        "input_sha256": "Canonical UTF-8 JSON of one evidence row excluding input_sha256",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE.parents[3])
    parser.add_argument("--check", action="store_true", help="Only compare to the sealed manifest")
    args = parser.parse_args()
    result = build(args.root)
    payload = encode(result) + b"\n"
    if args.check or OUTPUT.exists():
        check(OUTPUT.read_bytes() == payload, "sealed core history differs")
    else:
        with OUTPUT.open("xb") as fp:
            fp.write(payload)
    print(sha(payload), result["chosen"])
