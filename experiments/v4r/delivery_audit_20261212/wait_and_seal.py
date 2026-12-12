"""Wait for completed read-only postprocessing, then verify USB delivery once.

This is independent operations glue. It never imports or runs flight modules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone


VERIFIER = Path(__file__).with_name("verify_and_seal.py")
STATUS_NAME = "seal_status.jsonl"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append(status_path: Path, **record: object) -> None:
    row = {"utc": datetime.now(timezone.utc).isoformat(), **record}
    with status_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def postprocess_state(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing postprocess status log: {path}")
    raw = path.read_text(encoding="utf-8")
    # A concurrent append may expose an incomplete final line on removable media.
    complete = raw.rsplit("\n", 1)[0] if not raw.endswith("\n") else raw
    lines = complete.splitlines()
    if not lines:
        raise ValueError("Empty postprocess status log")
    rows = [json.loads(line) for line in lines]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Invalid postprocess status record")
    if any(row.get("stage") == "HALTED" for row in rows):
        return "HALTED"
    if rows[-1].get("stage") == "COMPLETE":
        return "COMPLETE"
    return "WAITING"


def watch(p1: Path, delivery: Path, python: Path, verifier: Path,
          poll_seconds: float = 60.0, *, p2=None, transition=None) -> str:
    """Run one verifier process; refuse second watchers and automatic retries."""
    if poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")
    if not python.is_file() or not verifier.is_file():
        raise FileNotFoundError("Pinned Python or verifier is missing")
    args = []
    if verifier.resolve() == VERIFIER.resolve():
        if p2 is None or transition is None:
            raise ValueError("P2 and transition inputs are required")
        paths = dict(p1=p1, p2=p2, transition=transition, delivery=delivery)
        for key, path in paths.items():
            if key != "delivery" and delivery.resolve().is_relative_to(path.resolve()):
                raise ValueError("Delivery must be outside every input directory")
            args += [f"--{key}", str(path.resolve())]
    digest = sha256(verifier)
    delivery.mkdir(parents=True, exist_ok=True)
    status_path = delivery / STATUS_NAME
    if any((delivery / name).exists() for name in ("DELIVERY_MANIFEST.json", "DELIVERY_MANIFEST.sha256")):
        raise FileExistsError("Delivery manifest already exists; manual review required")
    with status_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                                 "stage": "WATCHING", "verifier_sha256": digest},
                                ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    while True:
        try:
            state = postprocess_state(p1 / "postprocess.jsonl")
            if state == "HALTED":
                append(status_path, stage="HALTED", reason="postprocess_halted")
                return "HALTED"
            if state == "COMPLETE":
                if sha256(verifier) != digest:
                    raise ValueError("Verifier changed while waiting")
                append(status_path, stage="STARTED", reason="postprocess_complete")
                result = subprocess.run([str(python), "-B", str(verifier), *args],
                                        cwd=verifier.parent, capture_output=True,
                                        text=True, encoding="utf-8", errors="replace")
                if result.returncode:
                    append(status_path, stage="HALTED", reason="delivery_verification_failed",
                           exit_code=result.returncode, stderr_tail=result.stderr[-4000:])
                    return "HALTED"
                append(status_path, stage="SEALED", exit_code=0,
                       verifier_output=result.stdout.strip()[-1000:])
                return "SEALED"
        except Exception as exc:
            append(status_path, stage="HALTED", reason="watcher_error",
                   error_type=type(exc).__name__, error=str(exc))
            return "HALTED"
        time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser()
    for key in ("p1", "p2", "transition", "delivery"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    status = watch(args.p1, args.delivery, Path(sys.executable), VERIFIER,
                   p2=args.p2, transition=args.transition)
    print(json.dumps({"status": status, "log": str(args.delivery / STATUS_NAME)}, ensure_ascii=False))
    if status != "SEALED":
        sys.exit(1)


if __name__ == "__main__":
    main()
