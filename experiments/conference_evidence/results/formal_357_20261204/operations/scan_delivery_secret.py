"""Check a verified delivery for the authorized credential without printing it."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import zipfile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delivery", type=Path, required=True)
    a = ap.parse_args()
    secret = os.environ.get("BSCC_SSH_PASSWORD", "").encode("utf-8")
    if not secret:
        raise RuntimeError("Credential must exist only in process environment")
    manifest_bytes = (a.delivery / "DELIVERY_MANIFEST.json").read_bytes()
    if secret in manifest_bytes or secret in (a.delivery / "DELIVERY_MANIFEST.sha256").read_bytes():
        raise RuntimeError("Credential found in delivery manifest")
    data = json.loads(manifest_bytes.decode("utf-8"))
    checked = 0
    hits = []
    for artifact in data["artifacts"]:
        path = a.delivery / artifact["path"]
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                tail = b""
                with archive.open(member) as stream:
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        if secret in tail + block:
                            hits.append(artifact["path"] + ":" + member)
                        tail = block[-len(secret):]
                checked += 1
    if hits:
        raise RuntimeError("Credential found in delivery members: " + ", ".join(hits[:10]))
    print(f"SECRET_SCAN_PASS members={checked}")


if __name__ == "__main__":
    main()
