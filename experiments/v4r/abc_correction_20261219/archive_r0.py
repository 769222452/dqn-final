"""Validate the historical ABC R0 morph collection, then export teacher rows only."""

import argparse
from pathlib import Path

import launch
from app import contract as c, head_panel as h, batches as b, cohorts


def collect(folder):
    model = h.reference_models(launch.BASE / "evidence")["11"]["head_pair"][0]
    (pin,) = model["fit_identity"]["plan_data"]
    manifest = c.read(folder / "binding.json")
    index = c.read(folder / "index.json")
    c.check(
        c.file_sha256(folder / "index.json") == pin["index_sha256"]
        and manifest["binding"]
        == c.content_hash({k: v for k, v in manifest.items() if k != "binding"})
        == index["binding"]
        == pin["binding"]
        and manifest["actor"] is None
        and manifest["experiment"] == model["fit_identity"]["experiment"]
        and manifest["morph"] is True
        and manifest["mode"] == c.LABEL
        and manifest["teacher"] == c.teacher_model()["sha256"],
        "incorrect original R0",
    )
    cases, held = cohorts.fit_block()
    c.check(
        c.content_hash(cases) == pin["cases_sha256"] == h.ABC_TRAIN
        and held == model["holdout_scenarios"]
        and len(index["records"]) == len(cases) == 800,
        "R0 training or validation split changed",
    )
    c.check(
        {p.name for p in (folder / "records").glob("*.json.gz")}
        == {case["case_id"] + ".json.gz" for case in cases},
        "incomplete R0 records",
    )
    records = []
    for i, (case, receipt) in enumerate(zip(cases, index["records"], strict=True), 1):
        key = case["case_id"]
        d, digest = b.payload(
            folder / "records" / (key + ".json.gz"), case, c.LABEL, pin["binding"], None, True
        )
        c.check(b.receipt(dict(d["row"], record_sha256=digest)) == receipt, "altered R0 flight " + key)
        records.append([key, [entry[:4] for entry in d["labels"]]])
        if i % 100 == 0:
            print("verified", i, flush=True)
    return dict(source=model["sha256"], index=pin["index_sha256"], rows=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("round", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = collect(args.round)
    b.save(args.out, dict(data, sha256=c.content_hash(data)))
    print("R0_OK", c.content_hash(data))
