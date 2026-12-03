"""Freeze and shard the cloud's conference evidence without changing raw data.

Run only after the formal allocation has exited and its analysis has been read.
Each ZIP has an internal per-file SHA256 manifest. The outer manifest pins every
ZIP's SHA256 and the scientific source/plan identities. Scientific failures are
kept as files and counted; process errors require --partial.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile


MAX_ARCHIVE_BYTES = 15 * 1024 * 1024
SHARD_SCHEMA = "conference-evidence-shard/1"
DELIVERY_SCHEMA = "conference-evidence-delivery/1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False) + "\n").encode("utf-8")


def checked_files(root: Path, prefix: str) -> list[tuple[str, Path]]:
    if not root.exists():
        return []
    if root.is_symlink():
        raise ValueError(f"Symlink source refused: {root}")
    result = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink source refused: {path}")
        if path.is_file():
            result.append(((Path(prefix) / path.relative_to(root)).as_posix(), path))
    return result


def file_entry(path: Path, arcname: str) -> tuple[str, Path]:
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    return arcname, path


def _zip_info(name: str) -> zipfile.ZipInfo:
    if name.startswith("/") or ".." in Path(name).parts or "\\" in name:
        raise ValueError(f"Unsafe archive member: {name}")
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    info.create_system = 3
    return info


def write_shard(path: Path, entries: list[tuple[str, Path]], label: str) -> dict:
    if not entries:
        raise ValueError("An empty shard has no evidence")
    if path.exists():
        raise FileExistsError(path)
    hashes = []
    names = set()
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        for name, source in entries:
            if name in names or name == "SHARD_MANIFEST.json":
                raise ValueError(f"Duplicate archive member: {name}")
            names.add(name)
            digest = hashlib.sha256()
            size = 0
            with source.open("rb") as raw, archive.open(_zip_info(name), "w", force_zip64=True) as target:
                for chunk in iter(lambda: raw.read(1 << 20), b""):
                    target.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            hashes.append({"path": name, "bytes": size, "sha256": digest.hexdigest()})
        shard_manifest = {"schema": SHARD_SCHEMA, "label": label,
                          "files": hashes, "file_count": len(hashes)}
        archive.writestr(_zip_info("SHARD_MANIFEST.json"), json_bytes(shard_manifest),
                         compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    return {"path": path.name, "bytes": path.stat().st_size,
            "sha256": sha256(path), "files": len(hashes), "label": label}


def shard_entries(directory: Path, label: str, entries: list[tuple[str, Path]],
                  max_bytes: int = MAX_ARCHIVE_BYTES) -> list[dict]:
    """Split by deterministic halves until every independently verifiable ZIP fits."""
    entries = sorted(entries)
    if not entries:
        return []
    output = []

    def visit(part: list[tuple[str, Path]]) -> None:
        index = len(output) + 1
        path = directory / f"{label}_{index:03d}.zip"
        receipt = write_shard(path, part, label)
        if receipt["bytes"] <= max_bytes:
            output.append(receipt)
            return
        # Only this just-built packaging artifact is removed. Original evidence
        # paths in `part` are never changed.
        path.unlink()
        if len(part) == 1:
            raise ValueError(f"Single raw file cannot fit a {max_bytes}-byte ZIP: {part[0][0]}")
        midpoint = len(part) // 2
        visit(part[:midpoint])
        visit(part[midpoint:])

    visit(entries)
    return output


def assert_not_running(formal: Path) -> None:
    """The formal driver holds this advisory lock for its whole execution."""
    try:
        import fcntl
    except ImportError:
        return  # Local unit tests; production cloud is Linux.
    lock = (formal / "driver.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise RuntimeError("Formal driver is still running") from exc
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()


def build_delivery(ops: Path, incoming: Path, out: Path, partial: bool = False,
                   max_bytes: int = MAX_ARCHIVE_BYTES) -> dict:
    ops, incoming, out = ops.resolve(), incoming.resolve(), out.resolve()
    formal = ops / "formal"
    if out.exists():
        raise FileExistsError(f"Refusing to replace an existing delivery: {out}")
    # out may be a sibling of formal, but never nested inside raw results.
    if (formal / "results") in out.parents:
        raise ValueError("Delivery cannot be inside raw case results")
    assert_not_running(formal)
    plan_file = incoming / "conference_full_plan.json"
    plan = read_json(plan_file)
    cases = plan["cases"]
    if plan.get("kind") != "full" or len(cases) != 357:
        raise ValueError("Expected the frozen 357-case full plan")
    case_ids = [case["case_id"] for case in cases]
    if len(set(case_ids)) != 357:
        raise ValueError("Duplicated case ID in plan")
    source = read_json(incoming / "source_manifest.json")
    frozen = read_json(incoming / "formal_manifest.json")
    if frozen["source_commit"] != source["commit"] or frozen["full_plan_sha256"] != sha256(plan_file):
        raise ValueError("Source/plan manifest mismatch")
    if frozen["source_manifest_sha256"] != sha256(incoming / "source_manifest.json") or \
       frozen["source_archive_sha256"] != source["archive_sha256"] or \
       sha256(incoming / "conference_source.tar.gz") != source["archive_sha256"]:
        raise ValueError("Source archive/manifest SHA256 mismatch")
    latest = read_json(formal / "latest_driver_summary.json")
    if latest["source_commit"] != source["commit"] or latest["plan_cases"] != 357:
        raise ValueError("Driver identity mismatch")
    if not partial and latest["status"] != "COMPLETE":
        raise ValueError(f"Formal batch is not complete: {latest['status']}")
    analysis_file = formal / "analysis" / "CLOUD_EVIDENCE.json"
    if not partial and not analysis_file.is_file():
        raise FileNotFoundError("Complete delivery requires the frozen analyzer output")
    analysis = read_json(analysis_file) if analysis_file.is_file() else None
    if analysis is not None:
        if analysis["expected_cases"] != 357 or (not partial and
             (not analysis["all_case_identity_verified"] or analysis["recorded_cases"] != 357)):
            raise ValueError("Analysis is incomplete or has mismatched identity")
        if analysis["plan_sha256"] != sha256(plan_file):
            raise ValueError("Analysis plan identity differs")
    results = formal / "results" / "full"
    if not results.is_dir():
        raise FileNotFoundError(results)
    extras = [p.name for p in results.iterdir() if p.name not in set(case_ids)]
    if extras:
        raise ValueError(f"Unexpected result directories: {extras[:10]}")
    by_scenario: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    stops = Counter()
    present = 0
    summaries = 0
    errors = 0
    for case in cases:
        case_id, scenario = case["case_id"], case["scenario_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scenario):
            raise ValueError(f"Unsafe scenario ID {scenario!r}")
        case_dir = results / case_id
        if not case_dir.exists():
            if not partial:
                raise FileNotFoundError(case_dir)
            continue
        present += 1
        if (case_dir / "summary.json").is_file():
            summary = read_json(case_dir / "summary.json")
            if summary.get("case_id") != case_id:
                raise ValueError(f"Summary case identity mismatch: {case_id}")
            summaries += 1
            stops[summary.get("stop", "MISSING_STOP")] += 1
        elif not partial:
            raise FileNotFoundError(case_dir / "summary.json")
        if (case_dir / "error.json").is_file():
            errors += 1
        for path in sorted(case_dir.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Symlink result refused: {path}")
            if path.is_file():
                arcname = (Path("formal/results/full") / case_id /
                           path.relative_to(case_dir)).as_posix()
                by_scenario[scenario].append((arcname, path))
    if not partial and (present != 357 or summaries != 357 or errors):
        raise ValueError(f"Unexpected complete result counts: {present}, {summaries}, {errors}")
    # Gather operations and pilot independently from formal raw case results.
    operations: list[tuple[str, Path]] = []
    for path in sorted(ops.iterdir()):
        if path.is_symlink():
            raise ValueError(f"Symlink operation refused: {path}")
        # This temporary transfer archive repeats case records already included
        # in the raw shards; keep its SHA receipt and local analysis provenance.
        if path.is_file() and path.name == "analysis-input-357.tar.gz":
            continue
        if path.is_file():
            operations.append(file_entry(path, f"operations/{path.name}"))
        elif path.is_dir() and path.name.startswith("pilot-job-"):
            operations += checked_files(path, f"operations/{path.name}")
    for path in sorted(incoming.iterdir()):
        if path.is_symlink():
            raise ValueError(f"Symlink incoming file refused: {path}")
        if path.is_file() and path.name != "conference_source.tar.gz":
            operations.append(file_entry(path, f"input/{path.name}"))
    for path in sorted(formal.iterdir()):
        if path.is_symlink():
            raise ValueError(f"Symlink formal file refused: {path}")
        if path.is_file() and path.name != "driver.lock":
            operations.append(file_entry(path, f"formal/{path.name}"))
        elif path.is_dir() and (path.name.startswith("attempt-") or path.name in
                                {"analysis", "blocked"}):
            operations += checked_files(path, f"formal/{path.name}")
    if not operations:
        raise ValueError("No operations or provenance files found")
    stage = out.with_name(out.name + f".building-{os.getpid()}")
    if stage.exists():
        raise FileExistsError(stage)
    stage.mkdir(parents=True)
    try:
        shards = stage / "shards"
        shards.mkdir()
        artifacts = []
        for scenario in sorted(by_scenario):
            artifacts += shard_entries(shards, f"raw_{scenario}", by_scenario[scenario], max_bytes)
        artifacts += shard_entries(shards, "operations", operations, max_bytes)
        for artifact in artifacts:
            artifact["path"] = "shards/" + artifact["path"]
        if not artifacts:
            raise ValueError("No evidence shards produced")
        manifest = {"schema": DELIVERY_SCHEMA,
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "PARTIAL" if partial else "COMPLETE",
                    "source_commit": source["commit"], "source_tree": source["tree"],
                    "source_archive_sha256": source["archive_sha256"],
                    "source_archive_bytes": source["archive_bytes"],
                    "source_archive_cloud_path": str(incoming / "conference_source.tar.gz"),
                    "source_manifest_sha256": sha256(incoming / "source_manifest.json"),
                    "formal_manifest_sha256": sha256(incoming / "formal_manifest.json"),
                    "full_plan_sha256": sha256(plan_file), "planned_cases": 357,
                    "present_case_dirs": present, "summaries": summaries,
                    "process_error_files": errors, "scientific_stops": dict(sorted(stops.items())),
                    "driver_status": latest["status"],
                    "analysis_sha256": sha256(analysis_file) if analysis is not None else None,
                    "artifact_count": len(artifacts),
                    "raw_artifact_count": sum(a["label"].startswith("raw_") for a in artifacts),
                    "file_count": sum(a["files"] for a in artifacts),
                    "artifacts": artifacts}
        body = json_bytes(manifest)
        (stage / "DELIVERY_MANIFEST.json").write_bytes(body)
        (stage / "DELIVERY_MANIFEST.sha256").write_text(
            hashlib.sha256(body).hexdigest() + "  DELIVERY_MANIFEST.json\n", encoding="ascii")
        # The staging directory and raw inputs remain intact if this final move fails.
        stage.rename(out)
        return manifest
    except BaseException:
        # Preserve the staging directory on failure for diagnosis; never mutate
        # source results or existing deliveries.
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", type=Path, required=True)
    ap.add_argument("--incoming", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    result = build_delivery(args.ops, args.incoming, args.out, args.partial)
    print(json.dumps({k: result[k] for k in ("status", "source_commit", "planned_cases",
                 "summaries", "process_error_files", "artifact_count", "file_count")},
          sort_keys=True))


if __name__ == "__main__":
    main()
