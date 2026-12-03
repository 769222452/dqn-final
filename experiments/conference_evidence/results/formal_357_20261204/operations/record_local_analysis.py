"""Record the independent read-only analysis identity before cloud delivery."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import matplotlib
import numpy
import yaml


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *args],
        cwd=repo, text=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--driver", type=Path, required=True)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    output = a.analysis / "ANALYSIS_PROVENANCE.json"
    if output.exists():
        raise FileExistsError(output)
    commit = git(a.repo, "rev-parse", "HEAD")
    tree = git(a.repo, "rev-parse", "HEAD^{tree}")
    if git(a.repo, "status", "--porcelain"):
        raise ValueError("Scientific source checkout is dirty")
    driver = json.loads(a.driver.read_text(encoding="utf-8"))
    data = json.loads((a.analysis / "CLOUD_EVIDENCE.json").read_text(encoding="utf-8"))
    if commit != "eeffc415e057f94f4cce607591bb219166ef297f":
        raise ValueError("Unexpected scientific source commit")
    if driver["status"] != "COMPLETE" or driver["completed_cases"] != 357:
        raise ValueError("Formal driver not complete")
    if (data["expected_cases"] != 357 or data["recorded_cases"] != 357 or
            not data["all_case_identity_verified"]):
        raise ValueError("Analysis case coverage or identity failed")
    if len(data["cases"]) != 357 or not all(
            x["record_status"] == "COMPLETED" and x["stop"] == "SUCCESS" and
            x["source_commit"] == commit for x in data["cases"]):
        raise ValueError("Case outcome mismatch")
    if not all(x["fixed_identity_status"] == "VERIFIED" for x in data["cases"]
               if x["group"] in ("A", "B", "E")):
        raise ValueError("Fixed geometry verification failed")
    if not all(len(x["windows"]) == 4 and all(
            w["start"]["status"] == "STATE_RECORDED" and
            w["end"]["status"] == "STATE_RECORDED" for w in x["windows"])
            for x in data["cases"]):
        raise ValueError("Exact phase boundary coverage failed")
    if len(data["contrast_summary"]) != 16 or not all(
            x["complete_case_coverage"] for x in data["contrast_summary"]):
        raise ValueError("Paired comparison coverage failed")
    names = sorted(p.name for p in a.analysis.iterdir() if p.is_file())
    receipt = {
        "schema": "conference-2091-local-analysis-provenance/1",
        "reason": "Compatible rootless Slurm nodes remained fully allocated; original flights are cloud results and analysis uses an exact read-only snapshot.",
        "source_commit": commit,
        "source_tree": tree,
        "plan_sha256": sha(a.plan),
        "snapshot_sha256": sha(a.snapshot),
        "snapshot_files": 1071,
        "formal_driver_summary_sha256": sha(a.driver),
        "analysis_files": {name: {"size": (a.analysis / name).stat().st_size,
                                  "sha256": sha(a.analysis / name)} for name in names},
        "report_sha256": sha(a.report),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "yaml": yaml.__version__,
        "matplotlib": matplotlib.__version__,
        "case_count": 357,
        "case_statuses": {"COMPLETED_SUCCESS": 357},
        "paired_contrast_count": 16,
    }
    output.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2)
                      + "\n", encoding="utf-8")
    print(json.dumps({"source": commit, "tree": tree, "cases": 357,
                      "analysis_sha256": receipt["analysis_files"]["CLOUD_EVIDENCE.json"]["sha256"]}))


if __name__ == "__main__":
    main()
