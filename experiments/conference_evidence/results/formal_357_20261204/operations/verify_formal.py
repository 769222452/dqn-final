"""Check frozen formal plan and source identity before each allocation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal-manifest", type=Path, required=True)
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--full-plan", type=Path, required=True)
    a = ap.parse_args()
    formal = json.loads(a.formal_manifest.read_text(encoding="utf-8"))
    source = json.loads(a.source_manifest.read_text(encoding="utf-8"))
    plan = json.loads(a.full_plan.read_text(encoding="utf-8"))
    if formal["schema"] != "conference-formal-run/1":
        raise ValueError("Unexpected formal schema")
    if digest(a.source_manifest) != formal["source_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    if digest(a.full_plan) != formal["full_plan_sha256"]:
        raise ValueError("Full plan changed")
    if formal["source_commit"] != source["commit"] or formal["source_archive_sha256"] != source["archive_sha256"]:
        raise ValueError("Formal source identity differs")
    ids = [c["case_id"] for c in plan["cases"]]
    if plan["kind"] != "full" or len(ids) != 357 or ids != formal["case_ids"]:
        raise ValueError("Formal case list changed")
    print(json.dumps({"verified_commit": source["commit"], "case_count": 357,
                      "full_plan_sha256": formal["full_plan_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
