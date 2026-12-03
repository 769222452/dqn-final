"""Freeze the formal 357-case plan against the already-packaged source."""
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
    ap.add_argument("--source-manifest", type=Path, required=True)
    ap.add_argument("--full-plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    source = json.loads(a.source_manifest.read_text(encoding="utf-8"))
    plan = json.loads(a.full_plan.read_text(encoding="utf-8"))
    cases = plan["cases"]
    ids = [c["case_id"] for c in cases]
    if source["schema"] != "conference-cloud-package/1":
        raise ValueError("Source manifest schema differs")
    if plan["kind"] != "full" or len(cases) != 357 or len(set(ids)) != 357:
        raise ValueError("Formal plan must contain 357 unique cases")
    if {c["group"] for c in cases} != set("ABCDE"):
        raise ValueError("Formal plan lacks an A-E group")
    if len({c["scenario_id"] for c in cases}) != 21:
        raise ValueError("Formal plan lacks 21 scenarios")
    manifest = {"schema": "conference-formal-run/1", "source_commit": source["commit"],
                "source_archive_sha256": source["archive_sha256"],
                "source_manifest_sha256": digest(a.source_manifest),
                "full_plan_sha256": digest(a.full_plan), "case_count": len(cases),
                "case_ids": ids}
    if a.out.exists():
        if json.loads(a.out.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing formal manifest differs")
    else:
        a.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "case_ids"}, sort_keys=True))


if __name__ == "__main__":
    main()
