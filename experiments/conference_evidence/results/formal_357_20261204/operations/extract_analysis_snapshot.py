"""Extract only the three read-only case records needed for independent analysis."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path, PurePosixPath


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256()
    with args.archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != args.sha256.lower():
        raise ValueError("Analysis snapshot SHA256 mismatch")
    if args.out.exists():
        raise FileExistsError(args.out)
    with tarfile.open(args.archive, "r:gz") as archive:
        members = archive.getmembers()
        if len(members) != 1071:
            raise ValueError(f"Expected 1071 records, got {len(members)}")
        for member in members:
            path = PurePosixPath(member.name)
            if (not member.isfile() or len(path.parts) != 4 or
                path.parts[:2] != ("results", "full") or
                path.name not in ("identity.json", "summary.json", "steps.jsonl") or
                ".." in path.parts):
                raise ValueError(f"Unsafe or unexpected member: {member.name}")
        args.out.mkdir(parents=True)
        for member in members:
            target = args.out.joinpath(*PurePosixPath(member.name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"EXTRACTED={len(members)} SHA256={actual}")


if __name__ == "__main__":
    main()
