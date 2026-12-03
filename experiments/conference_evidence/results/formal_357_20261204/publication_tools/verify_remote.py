"""Verify published blobs from an immutable GitHub commit by SHA256 and Git SHA1.

Uses public raw.githubusercontent.com; no credentials or large base64 tool output.
Never overwrites an existing local file with different contents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


def digests(path: Path, size: int) -> tuple[int, str, str]:
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(f"blob {size}\0".encode())
    seen = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            seen += len(chunk)
            sha256.update(chunk)
            git_sha1.update(chunk)
    return seen, sha256.hexdigest(), git_sha1.hexdigest()


def download(url: str, target: Path) -> None:
    tmp = target.with_name(target.name + f".partial-{os.getpid()}")
    try:
        with urlopen(url, timeout=90) as response, tmp.open("xb") as stream:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {url}")
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True,
                   help="Output of prepare_publication.py")
    p.add_argument("--commit", required=True,
                   help="Published immutable remote commit SHA, not branch name")
    p.add_argument("--download-dir", type=Path, required=True)
    p.add_argument("--archives-only", action="store_true")
    a = p.parse_args()
    if len(a.commit) != 40 or any(c not in "0123456789abcdef" for c in a.commit):
        raise SystemExit("--commit must be a full lowercase SHA")
    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    if manifest["schema"] != "conference-github-publication-v1":
        raise SystemExit("Unexpected manifest schema")
    repo = manifest["repository_full_name"]
    entries = [e for e in manifest["entries"]
               if not a.archives_only or e["path"].lower().endswith((".zip", ".tar.gz"))]
    if not entries:
        raise SystemExit("No files selected")
    checked = 0
    total_bytes = 0
    for entry in entries:
        path = entry["path"]
        dest = a.download_dir / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            encoded = "/".join(quote(part, safe="") for part in path.split("/"))
            url = f"https://raw.githubusercontent.com/{repo}/{a.commit}/{encoded}"
            for attempt in range(3):
                try:
                    download(url, dest)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(5 * (attempt + 1))
        size, sha256, blob_sha = digests(dest, entry["bytes"])
        if (size, sha256, blob_sha) != (entry["bytes"], entry["sha256"], entry["sha"]):
            raise SystemExit(f"Remote byte mismatch: {path}")
        checked += 1
        total_bytes += size
        print(f"VERIFIED {path} {size} {sha256}")
    print(json.dumps({"commit": a.commit, "files_verified": checked,
                      "bytes_verified": total_bytes}, sort_keys=True))


if __name__ == "__main__":
    main()
