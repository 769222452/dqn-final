"""Verify completed V4R recovery evidence and seal the USB delivery.

This is operations-only code. It does not import or run any flight module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from datetime import datetime, timezone


EXPERIMENT_ID = "d631460ebea26024c32a54240279a6ed6062553ee9a866bc98b9539ca6a85721"
LEGACY_SCHEMA = "v4r-recovery-usb-delivery/1"
SCHEMA = "v4r-recovery-usb-delivery/2"
RECEIPT = "VERIFIED_INPUTS.json"
MANIFEST = "DELIVERY_MANIFEST.json"
CHECKSUM = "DELIVERY_MANIFEST.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    def unique(pairs):
        data = {}
        for k, v in pairs:
            if k in data:
                raise ValueError(f"Duplicate JSON key {k!r} in {path}")
            data[k] = v
        return data
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def last_jsonl(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty operations log: {path}")
    value = json.loads(lines[-1])
    if not isinstance(value, dict):
        raise ValueError(f"Invalid final operations record: {path}")
    return value


def relative_file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe manifest path: {name!r}")
    relative = PurePosixPath(name)
    if (relative.is_absolute() or not relative.parts or relative.as_posix() != name
            or ".." in relative.parts):
        raise ValueError(f"Unsafe manifest path: {name!r}")
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Manifest path escapes its root: {name!r}")
    return path


def files_under(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(root)
    result = {}
    for path in root.rglob("*"):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError(f"Symlink in delivery tree: {path}")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            if name in result:
                raise ValueError(f"Duplicate file path: {name}")
            result[name] = path
    return result


def check_p1_manifest(root: Path, experiment_id: str) -> tuple[dict, str]:
    evidence = root / "evidence_manifest.json"
    body = read_json(evidence)
    if body.get("schema") != "v4r-recovery-expanded-evidence/1" or body.get("experiment_id") != experiment_id:
        raise ValueError("P1 evidence manifest identity mismatch")
    rows = body.get("files")
    if not isinstance(rows, list) or body.get("file_count") != len(rows):
        raise ValueError("P1 evidence manifest count mismatch")
    listed = {}
    total = 0
    for row in rows:
        name = row["path"]
        if name in listed:
            raise ValueError(f"Duplicate P1 evidence entry: {name}")
        path = relative_file(root, name)
        if not path.is_file() or path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
            raise ValueError(f"P1 evidence hash/size mismatch: {name}")
        listed[name] = path
        total += row["bytes"]
    if total != body.get("total_bytes"):
        raise ValueError("P1 evidence total bytes mismatch")
    expected = {"manifest.json"}
    expected.update(name for name in files_under(root / "cases") for name in ("cases/" + name,))
    expected.update(path.name for path in root.glob("summary_*.json") if path.is_file())
    expected.update("replay_audits/" + name for name in files_under(root / "replay_audits"))
    if set(listed) != expected:
        raise ValueError(f"P1 scientific-file coverage differs: missing={len(expected-set(listed))}, extra={len(set(listed)-expected)}")
    return body, sha256(evidence)


def check_complete(p1: Path, p2: Path, transition: Path, experiment_id: str) -> tuple[dict, str]:
    if last_jsonl(p1 / "postprocess.jsonl").get("stage") != "COMPLETE":
        raise ValueError("P1 postprocessing is not complete")
    if last_jsonl(p1 / "operations.jsonl").get("stage") != "COMPLETE":
        raise ValueError("P1 certified run is not complete")
    summaries = [read_json(path) for path in p1.glob("summary_*.json")]
    complete = [row for row in summaries if row.get("stage") == "EXPANDED_PAIRS_RECORDED"
                and row.get("experiment_id") == experiment_id]
    if len(complete) != 1 or complete[0].get("parent_cases") != 24 or complete[0].get("selected_cases") != 24:
        raise ValueError("Expected one complete 24-case P1 summary")
    rank = read_json(p2 / "rank_analysis.json")
    if rank.get("status") != "COMPLETE" or rank.get("experiment_id") != experiment_id:
        raise ValueError("P2 rank analysis is not complete or has wrong identity")
    if rank.get("input_manifest_sha256") != sha256(p1 / "manifest.json"):
        raise ValueError("P2 analysis was not made from this P1 manifest")
    input_hashes = rank.get("input_file_sha256")
    if not isinstance(input_hashes, dict) or not input_hashes:
        raise ValueError("P2 input file hashes are missing")
    for name, expected_hash in input_hashes.items():
        if sha256(relative_file(p1, name)) != expected_hash:
            raise ValueError(f"P2 input differs from the delivered P1 evidence: {name}")
    for name in ("RANK_AUDIT_ZH.md", "screened_candidates.csv"):
        if not (p2 / name).is_file():
            raise FileNotFoundError(p2 / name)
    replay = read_json(transition / "audit.json")
    if replay.get("status") != "VALID":
        raise ValueError("Transition-state replay was not VALID")
    scientific, manifest_hash = check_p1_manifest(p1, experiment_id)
    if (p1 / ".certified_suffix_lock").exists():
        raise ValueError("Certified suffix lock still exists")
    return scientific, manifest_hash


def make_inventory(roots: dict[str, Path]) -> list[dict]:
    inventory = []
    for key, root in roots.items():
        for name, path in sorted(files_under(root).items()):
            inventory.append({"root": key, "path": name,
                              "bytes": path.stat().st_size, "sha256": sha256(path)})
    return inventory


def atomic_write_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Existing delivery file differs: {path}")
        return
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".tmp-", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"Concurrent delivery file write: {path}")
        if os.name == "nt":
            temp.rename(path)  # Windows refuses an existing destination.
        else:
            os.link(temp, path)  # POSIX rename would replace it.
    finally:
        if temp.exists():
            temp.unlink()


def verify_delivery(path: Path, roots: dict[str, Path], experiment_id: str) -> dict:
    body = read_json(path)
    if body.get("schema") not in (LEGACY_SCHEMA, SCHEMA) or body.get("experiment_id") != experiment_id:
        raise ValueError("Cross-directory delivery identity mismatch")
    if body.get("roots") != {key: root.name for key, root in roots.items()}:
        raise ValueError("Cross-directory root names changed")
    rows = body.get("files")
    if not isinstance(rows, list) or body.get("file_count") != len(rows):
        raise ValueError("Cross-directory file count mismatch")
    seen = set()
    total = 0
    for row in rows:
        key, name = row["root"], row["path"]
        if key not in roots or (key, name) in seen:
            raise ValueError(f"Unexpected or repeated delivery file: {key}/{name}")
        seen.add((key, name))
        source = relative_file(roots[key], name)
        if not source.is_file() or source.stat().st_size != row["bytes"] or sha256(source) != row["sha256"]:
            raise ValueError(f"Delivery file hash/size mismatch: {key}/{name}")
        total += row["bytes"]
    actual = {(key, name) for key, root in roots.items() for name in files_under(root)}
    if seen != actual or total != body.get("total_bytes"):
        raise ValueError("Cross-directory file coverage or byte count mismatch")
    if body["schema"] == SCHEMA:
        receipt = _read_receipt(path.parent, roots, experiment_id, body.get("receipt_sha256"))
        if any(body.get(k) != receipt[k] for k in ("files", "file_count", "total_bytes", "review",
                                                   "p1_evidence_manifest_sha256", "p1_scientific_file_count")):
            raise ValueError("Delivery manifest differs from verified inputs")
    return body


def _encode(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _existing(delivery: Path) -> bool:
    return (delivery / MANIFEST).exists() or (delivery / CHECKSUM).exists()


def _separate(roots: dict[str, Path], delivery: Path) -> None:
    paths = [p.resolve() for p in (*roots.values(), delivery)]
    for i, path in enumerate(paths):
        if any(path.is_relative_to(other) or other.is_relative_to(path) for other in paths[:i]):
            raise ValueError("Input and delivery trees must be disjoint")


def prepare(roots: dict[str, Path], delivery: Path, experiment_id: str, review) -> str:
    """Verify a fixed set of inputs. The receipt is outside every input directory."""
    _separate(roots, delivery)
    if _existing(delivery):
        raise FileExistsError("Existing archive is read-only")
    files = make_inventory(roots)
    report = review()
    scientific, manifest_hash = check_p1_manifest(roots["p1"], experiment_id)
    if make_inventory(roots) != files:
        raise ValueError("Delivery inputs changed during verification")
    receipt = dict(schema="v4r-verified-inputs/1", experiment_id=experiment_id,
                   roots={key: root.name for key, root in roots.items()},
                   p1_evidence_manifest_sha256=manifest_hash,
                   p1_scientific_file_count=scientific["file_count"], review=report,
                   files=files, file_count=len(files), total_bytes=sum(r["bytes"] for r in files))
    data = _encode(receipt)
    atomic_write_once(delivery / RECEIPT, data)
    return hashlib.sha256(data).hexdigest()


def _read_receipt(delivery, roots, experiment_id, expected_sha256):
    path = delivery / RECEIPT
    if not expected_sha256 or sha256(path) != expected_sha256:
        raise ValueError("Verification receipt hash mismatch")
    receipt = read_json(path)
    if (receipt.get("schema") != "v4r-verified-inputs/1"
            or receipt.get("experiment_id") != experiment_id
            or receipt.get("roots") != {k: p.name for k, p in roots.items()}
            or sha256(path) != expected_sha256):
        raise ValueError("Verification receipt identity mismatch")
    return receipt


def verify_sealed(delivery: Path, roots: dict[str, Path], experiment_id: str) -> dict:
    """Read-only. Never recreate a missing checksum or rewrite an older seal."""
    path = delivery / MANIFEST
    digest = sha256(path)
    checksum = f"{digest}  {MANIFEST}\n".encode()
    if (delivery / CHECKSUM).read_bytes() != checksum:
        raise ValueError("Delivery manifest checksum sidecar mismatch")
    result = verify_delivery(path, roots, experiment_id)
    if digest != sha256(path) or (delivery / CHECKSUM).read_bytes() != checksum:
        raise ValueError("Delivery changed during verification")
    return result


def seal_verified(delivery: Path, roots: dict[str, Path], experiment_id: str, expected_sha256: str) -> dict:
    _separate(roots, delivery)
    if _existing(delivery):
        result = verify_sealed(delivery, roots, experiment_id)
        if result.get("receipt_sha256") != expected_sha256:
            raise ValueError("Existing archive has a different verification receipt")
        return result
    receipt = _read_receipt(delivery, roots, experiment_id, expected_sha256)
    if make_inventory(roots) != receipt["files"]:
        raise ValueError("Inputs or reports changed since verification")
    body = dict(receipt, schema=SCHEMA, receipt_sha256=expected_sha256,
                created_utc=datetime.now(timezone.utc).isoformat())
    destination = delivery / MANIFEST
    data = _encode(body)
    atomic_write_once(destination, data)
    if verify_delivery(destination, roots, experiment_id) != body or destination.read_bytes() != data:
        raise ValueError("Final verification differed from the prepared manifest")
    checksum = f"{hashlib.sha256(data).hexdigest()}  {MANIFEST}\n".encode()
    atomic_write_once(delivery / CHECKSUM, checksum)
    if (delivery / CHECKSUM).read_bytes() != checksum:
        raise ValueError("Delivery manifest checksum sidecar mismatch")
    return body


def seal(p1: Path, p2: Path, transition: Path, delivery: Path,
         experiment_id: str = EXPERIMENT_ID) -> dict:
    roots = {"p1": p1, "p2": p2, "transition": transition}
    if _existing(delivery):
        return verify_sealed(delivery, roots, experiment_id)

    def review():
        check_complete(p1, p2, transition, experiment_id)
        return {"status": "VERIFIED"}

    digest = prepare(roots, delivery, experiment_id, review)
    return seal_verified(delivery, roots, experiment_id, digest)


def main() -> None:
    parser = argparse.ArgumentParser()
    for key in ("p1", "p2", "transition", "delivery"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    roots = dict(p1=args.p1, p2=args.p2, transition=args.transition)
    body = (verify_sealed(args.delivery, roots, EXPERIMENT_ID) if args.check_only
            else seal(**roots, delivery=args.delivery))
    print(json.dumps({"status": "VERIFIED", "experiment_id": body["experiment_id"],
                      "file_count": body["file_count"], "total_bytes": body["total_bytes"],
                      "manifest": str(args.delivery / MANIFEST)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
