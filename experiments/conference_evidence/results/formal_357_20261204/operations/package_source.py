"""Package one clean, committed conference source tree for isolated cloud use."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", "-c", f"safe.directory={repo.as_posix()}", *args],
                       cwd=repo, capture_output=True, text=True, check=True)
    return p.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo, plan, out = a.repo.resolve(), a.plan.resolve(), a.out.resolve()
    if git(repo, "status", "--porcelain"):
        raise RuntimeError("Source checkout has uncommitted changes")
    commit = git(repo, "rev-parse", "HEAD")
    tree = git(repo, "write-tree")
    cases = json.loads(plan.read_text(encoding="utf-8"))["cases"]
    if len(cases) != 5 or {c["group"] for c in cases} != set("ABCDE"):
        raise ValueError("Pilot plan is not one case per A-E group")
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "conference_source.tar.gz"
    manifest = out / "source_manifest.json"
    if archive.exists() or manifest.exists():
        raise FileExistsError("Existing package; refusing overwrite")
    subprocess.run(["git", "-c", f"safe.directory={repo.as_posix()}", "archive",
                    "--format=tar.gz", f"--output={archive}", commit], cwd=repo, check=True)
    file_hashes: dict[str, str] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for item in tar:
            if not item.isfile():
                continue
            stream = tar.extractfile(item)
            assert stream is not None
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
            file_hashes[item.name] = h.hexdigest()
    required = ["experiments/conference_evidence/run_experiment.py",
                "experiments/conference_evidence/prepare_runtime.py",
                "data/geometry_f8d2000b/manifest.json",
                "data/geometry_f8d2000b/aerodynamics/p2_grid.npz",
                "data/surrogate_v4c/controller.npz",
                "data/surrogate_v4c/controller.json",
                "data/lookahead_v4c/AB_metrics.json",
                "data/lookahead_v4c/manifest.json"]
    missing = sorted(set(required) - file_hashes.keys())
    if missing:
        archive.unlink()
        raise ValueError(f"Required committed assets missing: {missing}")
    obj = {"schema": "conference-cloud-package/1", "commit": commit, "tree": tree,
           "archive_sha256": sha256(archive), "archive_bytes": archive.stat().st_size,
           "plan_sha256": sha256(plan), "plan_cases": len(cases), "file_sha256": file_hashes}
    manifest.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(json.dumps({"commit": commit, "tree": tree, "archive_bytes": archive.stat().st_size,
                      "archive_sha256": obj["archive_sha256"], "files": len(file_hashes)}, sort_keys=True))


if __name__ == "__main__":
    main()
