"""Describe one staged, append-only Git tree for GitHub connector publication.

The manifest is written outside the repository. It contains no blob contents or
credentials. The connector should upload each listed blob, then create one tree
against ``remote_base_tree`` and verify its SHA equals ``local_target_tree``.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *args], cwd=repo
    )


def sha256_blob(repo: Path, blob_sha: str) -> str:
    h = hashlib.sha256()
    proc = subprocess.Popen(
        ["git", "-c", f"safe.directory={repo.as_posix()}", "cat-file", "blob", blob_sha],
        cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    while chunk := proc.stdout.read(1024 * 1024):
        h.update(chunk)
    err = proc.stderr.read() if proc.stderr else b""
    if proc.wait() != 0:
        raise RuntimeError(f"git cat-file failed: {err.decode(errors='replace')}")
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--remote-parent", required=True)
    p.add_argument("--remote-base-tree", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allowed-prefix", default="experiments/conference_evidence/")
    p.add_argument("--max-blob-mib", type=float, default=15.0)
    a = p.parse_args()
    repo = a.repo.resolve()
    assert (repo / ".git").exists(), repo
    assert len(a.remote_parent) == len(a.remote_base_tree) == 40
    local_head = git(repo, "rev-parse", "HEAD").decode().strip()
    base_tree = git(repo, "rev-parse", "HEAD^{tree}").decode().strip()
    if base_tree != a.remote_base_tree:
        raise SystemExit(f"Local HEAD tree {base_tree} differs from remote base tree {a.remote_base_tree}")
    if subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", "diff", "--quiet"], cwd=repo
    ).returncode != 0:
        raise SystemExit("Unstaged tracked changes exist; finish or discard before publication")
    deleted = git(repo, "diff", "--cached", "--name-only", "-z", "--diff-filter=D")
    if deleted:
        raise SystemExit("Staged deletion detected; publication must be append-only")
    paths = sorted(x.decode("utf-8") for x in git(
        repo, "diff", "--cached", "--name-only", "-z", "--diff-filter=AMT"
    ).split(b"\0") if x)
    if not paths:
        raise SystemExit("No staged files")
    entries = []
    for path in paths:
        if not path.startswith(a.allowed_prefix):
            raise SystemExit(f"Staged path outside allowed prefix: {path}")
        raw = git(repo, "ls-files", "--stage", "-z", "--", path)
        if raw.count(b"\0") != 1:
            raise SystemExit(f"Expected one index entry: {path}")
        left, indexed_path = raw[:-1].split(b"\t", 1)
        mode, blob_sha, stage = left.decode().split(" ")
        if indexed_path.decode("utf-8") != path or stage != "0" or mode not in ("100644", "100755"):
            raise SystemExit(f"Unexpected index state: {path}")
        size = int(git(repo, "cat-file", "-s", blob_sha).decode())
        if size > a.max_blob_mib * 1024 * 1024:
            raise SystemExit(f"Blob exceeds configured upload limit: {path}, {size} bytes")
        entries.append({
            "path": path, "mode": mode, "type": "blob", "sha": blob_sha,
            "bytes": size, "sha256": sha256_blob(repo, blob_sha),
        })
    target_tree = git(repo, "write-tree").decode().strip()
    manifest = {
        "schema": "conference-github-publication-v1",
        "repository_full_name": "769222452/dqn-final",
        "branch": "conference-300s-2091-evidence",
        "local_head": local_head,
        "remote_parent": a.remote_parent,
        "remote_base_tree": a.remote_base_tree,
        "local_target_tree": target_tree,
        "entries": entries,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(entries), "bytes": sum(e["bytes"] for e in entries),
                      "local_target_tree": target_tree, "manifest": str(a.out)}, sort_keys=True))


if __name__ == "__main__":
    main()
