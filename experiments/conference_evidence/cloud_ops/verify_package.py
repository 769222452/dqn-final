"""Verify transferred source archive, plan, and every extracted source file."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--source", type=Path)
    a = ap.parse_args()
    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    if manifest["schema"] != "conference-cloud-package/1":
        raise ValueError("Unrecognized cloud package schema")
    if not re.fullmatch(r"[0-9a-f]{40}", manifest["commit"]):
        raise ValueError("Invalid commit pin")
    if digest(a.archive) != manifest["archive_sha256"]:
        raise ValueError("Archive SHA256 differs")
    if digest(a.plan) != manifest["plan_sha256"]:
        raise ValueError("Plan SHA256 differs")
    if a.source:
        source = a.source.resolve()
        declared = manifest["file_sha256"]
        for name, expected in declared.items():
            path = (source / name).resolve()
            if not path.is_relative_to(source) or not path.is_file():
                raise ValueError(f"Missing or outside source tree: {name}")
            if digest(path) != expected:
                raise ValueError(f"Source SHA256 differs: {name}")
        print(json.dumps({"verified_commit": manifest["commit"],
                          "verified_source_files": len(declared)}, sort_keys=True))
    else:
        print(json.dumps({"verified_commit": manifest["commit"],
                          "verified_archive_bytes": a.archive.stat().st_size}, sort_keys=True))


if __name__ == "__main__":
    main()
