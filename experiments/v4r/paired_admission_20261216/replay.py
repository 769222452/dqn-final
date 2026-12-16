"""Offline, descriptive replay of the stopped seed-17 development archive.

Only the 41 files in the pinned compact export are read. No execution,
selection, or adoption of a model takes place here.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from target_rl.v4r.paired_evidence import strict_json

from .admission import compare
from .diagnostics import latency, persistence

MANIFEST_SHA = "3f9dba19bbca8c346518053c7df2175b3e3d3e5cb24401152398908419c38664"
COHORTS = {
    "train": "4d8ba028b2c887bebbfbb9e154c1f191b8508e9db7729e786b9040496dc91407",
    "dev": "4ec5b60887e7febcab25895c2ec79ea5a6a6d0466344549da207f1dab2152626",
}
ARMS = ("fixed", "morph")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _export(root):
    def read(name):
        path = root / name
        _require(path.resolve() == path and path.is_file(), f"unsafe or missing {name}")
        return path.read_bytes()

    manifest = read("cohorts.sha256")
    _require(hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA, "unrecognized export manifest")
    files = {}
    for line in manifest.decode("ascii").splitlines():
        digest, name = line.split("  ")
        blob = read(name)
        _require(hashlib.sha256(blob).hexdigest() == digest, f"changed export {name}")
        files[Path(name).name.removesuffix(".json.gz")] = strict_json(gzip.decompress(blob).decode())
    return files


def _cases(meta, split):
    digest, members = meta["cohorts"][split]
    _require(digest == COHORTS[split] and len(members) == 800, f"wrong {split} cohort")
    ids = {cid: sid for cid, sid, _, _ in members}
    _require(len(ids) == len(members) and len(set(ids.values())) == 400, f"duplicate IDs in {split}")
    _require(
        all(
            {f"ld_{sid[3:]}_F", f"ld_{sid[3:]}_M"} <= ids.keys()
            and ids[f"ld_{sid[3:]}_F"] == ids[f"ld_{sid[3:]}_M"] == sid
            for sid in set(ids.values())
        ),
        f"incomplete scenario pair in {split}",
    )
    return ids


def _rows(raw, batch, ids, pending):
    rows, seen = [], set()
    for cid, category, reward, _, _, seconds, _, _, _ in raw:
        _require(cid in ids and cid not in seen, f"duplicate or unexpected case {cid}")
        rows.append(
            dict(
                case_id=cid,
                scenario_id=ids[cid],
                failure_category=category,
                hit=category == "COMPLETED_HIT",
                G=reward,
                wall_s=seconds,
            )
        )
        seen.add(cid)
    missing = sorted(ids.keys() - seen)
    _require(
        missing == batch["missing"]
        and len(rows) == batch["n"]
        and batch["source"].get("unindexed", False) is pending
        and (not missing or pending),
        "invalid batch completeness or unreported missing case",
    )
    return rows


def _describe(old, new, cases, rule):
    result = compare(old, new, cases, rule=rule)
    # Retrospective comparisons are never input to the prospective gate.
    del result["accepted"]
    result["diagnostic_flags"] = result.pop("reasons")
    return result


def replay(archive: Path):
    files = _export(Path(archive).resolve())
    meta = files["meta"]
    protocol = strict_json(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
    ref, rule = protocol["reference"], protocol["admission"]
    _require(
        meta["commit"] == ref["source_commit"]
        and meta["experiment"] == ref["experiment"]
        and ref["use"] == "historical_development_reference_only",
        "wrong historical identity",
    )
    ids = {k: _cases(meta, k) for k in COHORTS}
    _require(set(ids["train"].values()).isdisjoint(ids["dev"].values()), "split overlap")
    cases = [dict(case_id=k, scenario_id=v) for k, v in ids["dev"].items()]
    models = {(a, n): (sha, g, info) for a, n, sha, g, info in meta["models"]}
    batches = {(b["arm"], b["split"], b["index"]): b for b in meta["batches"]}
    _require(
        len(models) == len(meta["models"]) == 20 and len(batches) == len(meta["batches"]) == 40,
        "missing or duplicate metadata",
    )
    arms, reference_rows = {}, {}
    for arm in ARMS:
        history, generations, training, adjacent = [], [], [], []
        for n in range(1, 11):
            file_sha, g, info = models[arm, n]
            train = batches[arm, "train", n - 1]
            dev = batches[arm, "dev", n]
            visits = _rows(files[f"{arm}_round_{n - 1:02}"], train, ids["train"], False)
            rows = _rows(files[f"{arm}_development_v{n:02}"], dev, ids["dev"], n == 10)
            training.extend(visits)
            hits = sum(r["hit"] for r in rows)
            if n == 10:
                _require(g is None, "unclosed generation unexpectedly scored")
                missing = dev["missing"]
                partial = dict(
                    generation=n,
                    returned=len(rows),
                    missing_ids=missing,
                    hits=hits,
                    hit_count_bounds=[hits, hits + len(missing)],
                    hit_rate_bounds=[x / len(cases) for x in (hits, hits + len(missing))],
                    timing=latency(rows),
                    generation_closed=False,
                )
                continue
            _require(
                g["generation"] == n
                and g["seed"] == 17
                and g["experiment"] == meta["experiment"]
                and g["morph"] is (arm == "morph")
                and g["file_sha256"] == file_sha
                and g["model_sha256"] == info["sha256"]
                and g["development_sha256"] == dev["source"]["index"]
                and g["collection_sha256"] == train["source"]["index"],
                "wrong model or batch identity",
            )
            _require(
                g["development_hits"] == hits
                and g["development_categories"] == Counter(r["failure_category"] for r in rows)
                and g["collection_categories"] == Counter(r["failure_category"] for r in visits)
                and math.isclose(
                    g["development_mean_G"],
                    math.fsum(r["G"] for r in rows) / len(rows),
                    rel_tol=0,
                    abs_tol=1e-12,
                ),
                "generation totals disagree",
            )
            if history:
                adjacent.append(
                    dict(previous=n - 1, generation=n, **_describe(history[-1], rows, cases, rule))
                )
            generations.append(
                dict(
                    generation=n,
                    hits=hits,
                    mean_G=g["development_mean_G"],
                    model_sha256=info["sha256"],
                    file_sha256=file_sha,
                    timing=latency(rows),
                )
            )
            history.append(rows)
        best = max(generations, key=lambda v: (v["hits"], v["mean_G"], -v["generation"]))
        # For the fixed arm model_sha256 is the inner model, not the adapter's file hash.
        _require(
            (best["generation"], best["model_sha256"]) == (ref[arm]["generation"], ref[arm]["sha256"]),
            "historical reference mismatch",
        )
        reference_rows[arm] = history[best["generation"] - 1]
        arms[arm] = dict(
            reference=best,
            generations=generations,
            unclosed=partial,
            adjacent=adjacent,
            persistence=persistence(history, cases),
            development_timing=latency([r for rows in history for r in rows]),
            collection_timing=latency(training),
        )
    return dict(
        schema="v4r-historical-replay/1",
        descriptive_only=True,
        test_access=False,
        note="Same development cohort used for selection. Nominal intervals only.",
        experiment=meta["experiment"],
        source_commit=meta["commit"],
        cohorts=COHORTS,
        export_sha256=MANIFEST_SHA,
        arms=arms,
        historical_reference_contrast=_describe(
            reference_rows["fixed"], reference_rows["morph"], cases, rule
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.archive.resolve(), args.out
    if out.is_dir() or out.suffix.lower() != ".json":
        out /= "replay.json"
    if out.resolve().is_relative_to(root) or out.is_symlink() or out.exists():
        parser.error("choose a new output file outside the archive")
    result = replay(root)
    data = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(data + "\n")
    print(out)


if __name__ == "__main__":
    main()
