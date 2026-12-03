"""Download a frozen formal delivery through the pinned BSCC SSH helper.

The existing cloud results are read-only. Existing local files are reused only
when their SHA256 matches the manifest; a different local file is never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_member(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name and not name.startswith("/") and "\\" not in name and
                not any(part in ("", ".", "..") for part in path.parts))


def verify_delivery(root: Path) -> dict:
    root = root.resolve()
    manifest_file = root / "DELIVERY_MANIFEST.json"
    receipt_file = root / "DELIVERY_MANIFEST.sha256"
    expected_manifest = receipt_file.read_text(encoding="ascii").split()[0]
    if sha256(manifest_file) != expected_manifest:
        raise ValueError("Delivery manifest checksum mismatch")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema") != "conference-evidence-delivery/1":
        raise ValueError("Unexpected delivery manifest schema")
    artifacts = manifest["artifacts"]
    if len(artifacts) != manifest["artifact_count"]:
        raise ValueError("Artifact count mismatch")
    seen_files: set[str] = set()
    for artifact in artifacts:
        relative = artifact["path"]
        if not safe_member(relative) or not relative.startswith("shards/"):
            raise ValueError(f"Unsafe artifact path {relative!r}")
        path = root.joinpath(*PurePosixPath(relative).parts)
        if path.stat().st_size != artifact["bytes"] or sha256(path) != artifact["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {relative}")
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or names.count("SHARD_MANIFEST.json") != 1:
                raise ValueError(f"Duplicate or missing shard manifest: {relative}")
            internal = json.loads(archive.read("SHARD_MANIFEST.json"))
            if internal.get("schema") != "conference-evidence-shard/1" or \
               internal.get("label") != artifact["label"]:
                raise ValueError(f"Shard identity mismatch: {relative}")
            listed = internal["files"]
            if len(listed) != artifact["files"] or internal["file_count"] != len(listed):
                raise ValueError(f"Shard file count mismatch: {relative}")
            expected = {item["path"] for item in listed}
            if len(expected) != len(listed) or expected != set(names) - {"SHARD_MANIFEST.json"}:
                raise ValueError(f"Shard member list mismatch: {relative}")
            for item in listed:
                name = item["path"]
                if not safe_member(name) or name in seen_files:
                    raise ValueError(f"Unsafe or repeated logical evidence path: {name}")
                seen_files.add(name)
                digest = hashlib.sha256()
                size = 0
                with archive.open(name) as stream:
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        digest.update(block)
                        size += len(block)
                if size != item["bytes"] or digest.hexdigest() != item["sha256"]:
                    raise ValueError(f"Raw evidence checksum mismatch: {name}")
    if len(seen_files) != manifest["file_count"]:
        raise ValueError("Delivery logical file count mismatch")
    return {"status": manifest["status"], "source_commit": manifest["source_commit"],
            "planned_cases": manifest["planned_cases"], "summaries": manifest["summaries"],
            "artifacts": len(artifacts), "files_verified": len(seen_files)}


def _load_helper(path: Path):
    spec = importlib.util.spec_from_file_location("pinned_bscc_helper", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the pinned BSCC helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _download_one(sftp, remote: str, local: Path, expected_sha: str | None = None,
                  expected_bytes: int | None = None) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.exists():
        if expected_sha is not None and sha256(local) == expected_sha and \
           (expected_bytes is None or local.stat().st_size == expected_bytes):
            return
        raise FileExistsError(f"Existing content differs; refusing overwrite: {local}")
    with tempfile.TemporaryDirectory(prefix="evidence-download-", dir=local.parent) as tmp:
        target = Path(tmp) / local.name
        sftp.get(remote, str(target))
        if expected_bytes is not None and target.stat().st_size != expected_bytes:
            raise ValueError(f"Downloaded byte count mismatch: {remote}")
        if expected_sha is not None and sha256(target) != expected_sha:
            raise ValueError(f"Downloaded SHA256 mismatch: {remote}")
        if local.exists():
            raise FileExistsError(f"Destination appeared while downloading: {local}")
        target.rename(local)


def download(remote: str, out: Path, helper_path: Path) -> dict:
    if "BSCC_SSH_PASSWORD" not in os.environ:
        raise RuntimeError("BSCC_SSH_PASSWORD is required only in process environment")
    helper = _load_helper(helper_path)
    import paramiko
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(helper.PinnedKey())
    out.mkdir(parents=True, exist_ok=True)
    try:
        client.connect(helper.HOST, port=22, username="t6s012851@BSCC-T6",
                       password=os.environ["BSCC_SSH_PASSWORD"], timeout=20,
                       auth_timeout=30, banner_timeout=20, look_for_keys=False,
                       allow_agent=False)
        with client.open_sftp() as sftp:
            remote = remote.rstrip("/")
            receipt_remote = remote + "/DELIVERY_MANIFEST.sha256"
            manifest_remote = remote + "/DELIVERY_MANIFEST.json"
            with sftp.open(receipt_remote, "rb") as stream:
                receipt_data = stream.read()
            expected_manifest = receipt_data.decode("ascii").split()[0]
            receipt_local = out / "DELIVERY_MANIFEST.sha256"
            _download_one(sftp, receipt_remote, receipt_local,
                          hashlib.sha256(receipt_data).hexdigest(), len(receipt_data))
            _download_one(sftp, manifest_remote, out / "DELIVERY_MANIFEST.json",
                          expected_manifest)
            manifest = json.loads((out / "DELIVERY_MANIFEST.json").read_text(encoding="utf-8"))
            if manifest.get("schema") != "conference-evidence-delivery/1":
                raise ValueError("Unexpected delivery manifest schema")
            for artifact in manifest["artifacts"]:
                relative = artifact["path"]
                if not safe_member(relative) or not relative.startswith("shards/"):
                    raise ValueError(f"Unsafe archive path {relative!r}")
                destination = out.joinpath(*PurePosixPath(relative).parts)
                _download_one(sftp, remote + "/" + relative, destination,
                              artifact["sha256"], artifact["bytes"])
    finally:
        client.close()
    return verify_delivery(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", help="Remote cloud delivery directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--helper", type=Path, default=Path(
        "C:/Users/LENOVO/.codex/v4r-cloud-20261203/bscc.py"))
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    if a.verify_only:
        result = verify_delivery(a.out)
    else:
        if not a.remote:
            ap.error("--remote is required unless --verify-only")
        result = download(a.remote, a.out, a.helper)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
