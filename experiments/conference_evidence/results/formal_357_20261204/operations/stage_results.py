"""Stage the verified 357-flight evidence in a new, append-only Git directory.

This script copies evidence; it never modifies scientific source or raw cloud
results. It refuses a dirty checkout, a changed experimental identity, or an
existing destination. Run only after download_formal.py has verified the
delivery. By default it re-verifies each ZIP's internal file hashes as well.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess


EXPECTED_COMMIT = "eeffc415e057f94f4cce607591bb219166ef297f"
EXPECTED_TREE = "b782168a617fb735b4e72897c8d582914ad15e79"
RESULT_REL = Path("experiments/conference_evidence/results/formal_357_20261204")
MAX_FILE_BYTES = 15 * 1024 * 1024
EXPECTED_GROUPS = {"A": 21, "B": 21, "C": 21, "D": 147, "E": 147}
EXPECTED_SEEDS = {17, 23, 41, 59, 83, 97, 101}
EXPECTED_ARCHIVE_BYTES = 1991191797


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "safe.directory=" + repo.as_posix(), *args],
        cwd=repo, text=True, stderr=subprocess.PIPE).strip()


def safe_artifact(name: str) -> bool:
    path = PurePosixPath(name)
    return (len(path.parts) == 2 and path.parts[0] == "shards" and
            path.suffix == ".zip" and not path.is_absolute() and
            "\\" not in name and path.as_posix() == name and
            all(part not in ("", ".", "..") for part in path.parts))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_no_literal_secret(path: Path) -> None:
    """Reject recognizable credentials in text files, without exposing values."""
    data = path.read_bytes()
    markers = (b"-----BEGIN " + b"OPENSSH PRIVATE KEY-----",
               b"-----BEGIN " + b"RSA PRIVATE KEY-----",
               b"github" + b"_pat_", b"gh" + b"p_")
    secret = os.environ.get("BSCC_SSH_PASSWORD", "").encode("utf-8")
    if any(marker in data for marker in markers) or (secret and secret in data):
        raise ValueError(f"Possible credential in publication input: {path}")


def checked_copy(source: Path, target: Path, expected_sha: str | None = None,
                 expected_size: int | None = None) -> dict:
    """Write once and hash during the copy; leave a mismatch for inspection."""
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(source)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if source.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"Git file exceeds 15 MiB: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as raw, target.open("xb") as out:
        for chunk in iter(lambda: raw.read(1 << 20), b""):
            out.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if expected_sha is not None and digest.hexdigest() != expected_sha:
        raise ValueError(f"Copy SHA256 mismatch: {source}")
    if expected_size is not None and size != expected_size:
        raise ValueError(f"Copy size mismatch: {source}")
    return {"path": target.as_posix(), "bytes": size, "sha256": digest.hexdigest()}


def _contrast(report: dict, name: str, end_s: int) -> dict:
    matches = [row for row in report["contrast_summary"] if
               row["contrast"] == name and row["start_s"] == 0 and
               row["end_s"] == end_s]
    if len(matches) != 1 or not matches[0]["complete_case_coverage"]:
        raise ValueError(f"Incomplete contrast: {name} 0–{end_s}")
    return matches[0]


def readme(report: dict, delivery: dict) -> str:
    lines = [
        "# 2091 构型历史最大航程实跑证据",
        "",
        "正式批次在历史 1200 s 最大航程任务中运行 357 条完整认证飞行。",
        "所有案例的原始 `stop` 均为 `SUCCESS`；工程错误 0。",
        "固定构型 A/B/E 的构型编号经逐步记录核验。",
        "",
        "## 配对航程差值",
        "",
        "正值表示前一组的航程较长，单位 km。95% 区间按 21 个场景重采样。",
        "D/E 的 7 个策略种子共享这些场景，147 条记录不是 147 个独立场景。",
        "",
        "| 对比 | 0–300 s | 0–1200 s | 全程 95% 区间 |",
        "|---|---:|---:|---:|",
    ]
    for name in ("B-A", "C-B", "D-C", "D-E"):
        early, full = _contrast(report, name, 300), _contrast(report, name, 1200)
        ci = full["scenario_bootstrap_ci95_km"]
        lines.append("| {0} | {1:+.3f} | {2:+.3f} | [{3:+.3f}, {4:+.3f}] |".format(
            name, early["available_pair_mean_km"], full["available_pair_mean_km"],
            ci[0], ci[1]))
    lines += [
        "",
        "A 是固定构型常值 CL 加物理基线主控制路径，仍共用学习型安全前视；",
        "B 是固定构型常值 CL 加双阶段 OCP 代理主路径；C 只开放变构；",
        "D/E 使用同种子的历史 V16 策略迁移，分别允许变构/固定构型。",
        "C−B 的全程区间跨 0；D−C 的七种子结果有正有负。",
        "详见 [中文完整报告](FORMAL_REPORT_ZH.md)与 [逐例分析](analysis/CLOUD_EVIDENCE.json)。",
        "",
        "## 证据文件",
        "",
        "- `delivery/DELIVERY_MANIFEST.json`：全部归档、文件数量、源码和计划 SHA256。",
        "- `delivery/shards/*.zip`：全部原始 case、逐步日志、认证 proof、调度与预检证据。",
        "  每片包含 `SHARD_MANIFEST.json`，列明片内每个文件的大小和 SHA256。",
        "- `analysis/`：逐例、分阶段、配对 CSV，原始分析 JSON，PNG/PDF 图表及分析来源。",
        "- `provenance/`：冻结计划、源码包清单、调度摘要及分析来源。",
        "- `operations/`：执行、检查、分析、打包、下载和验证的运维脚本与日志说明。",
        "",
        "本目录中的压缩包共 {} 片，封存 {} 个原始/运维文件；".format(
            delivery["artifact_count"], delivery["file_count"]),
        "未把 12 GiB 原始目录解压后逐个提交到 Git。源码归档的 SHA256 已记录，",
        "科学源码本身在本分支；云端原始文件未删除。",
        "",
        "## 解释范围",
        "",
        "0–300 s 是原 1200 s 任务的前缀，不是单独 300 s 任务。",
        "21 个初始场景曾用于历史研究，不是全新的独立测试集。",
        "D/E 缺少 `2514.036 km` 所对应的原重训权重，因此是可加载 V16 策略迁移。",
        "2091 气动表缺少全库原生坐标和固定前缘几何证书；变构结果不能据此宣称",
        "完成了独立几何认证。",
        "",
        "可用 `operations/download_formal.py --verify-only --out <下载目录>` 检查",
        "归档外层 SHA256 与每片内全部 {} 个文件的 SHA256。".format(
            delivery["file_count"]),
        "",
    ]
    return "\n".join(lines)


def validate(repo: Path, delivery: Path, analysis: Path, report_file: Path,
             ops: Path, deep: bool) -> tuple[dict, dict, dict, dict]:
    repo = repo.resolve()
    if git(repo, "rev-parse", "HEAD") != EXPECTED_COMMIT or \
       git(repo, "rev-parse", "HEAD^{tree}") != EXPECTED_TREE:
        raise ValueError("Scientific source HEAD/tree differs")
    if git(repo, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Scientific source checkout is not clean")
    target = repo / RESULT_REL
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    receipt = delivery / "DELIVERY_MANIFEST.sha256"
    manifest_file = delivery / "DELIVERY_MANIFEST.json"
    recorded = receipt.read_text(encoding="ascii").split()[0]
    if sha256(manifest_file) != recorded:
        raise ValueError("Delivery manifest receipt differs")
    manifest = read_json(manifest_file)
    if (manifest.get("schema") != "conference-evidence-delivery/1" or
            manifest.get("status") != "COMPLETE" or
            manifest.get("source_commit") != EXPECTED_COMMIT or
            manifest.get("source_tree") != EXPECTED_TREE or
            manifest.get("planned_cases") != 357 or
            manifest.get("present_case_dirs") != 357 or
            manifest.get("summaries") != 357 or
            manifest.get("process_error_files") != 0 or
            manifest.get("driver_status") != "COMPLETE" or
            manifest.get("artifact_count") != 191 or
            manifest.get("raw_artifact_count") != 188 or
            manifest.get("file_count") != 158664 or
            manifest.get("scientific_stops") != {"SUCCESS": 357}):
        raise ValueError("Delivery coverage, status or source identity differs")
    artifacts = manifest["artifacts"]
    if len(artifacts) != 191 or len({a["path"] for a in artifacts}) != 191:
        raise ValueError("Duplicate or missing archive")
    if {a["label"] for a in artifacts} != \
       {"operations"} | {"raw_h3_{:02d}".format(i) for i in range(21)}:
        raise ValueError("Scenario archive coverage differs")
    if (sum(a["files"] for a in artifacts) != 158664 or
            sum(a["bytes"] for a in artifacts) != EXPECTED_ARCHIVE_BYTES):
        raise ValueError("Archive file count or total bytes differ")
    archive_paths = {a["path"] for a in artifacts if safe_artifact(a["path"])}
    actual_paths = {"shards/" + p.name for p in (delivery / "shards").glob("*.zip")}
    if archive_paths != actual_paths:
        raise ValueError("Delivery contains an unlisted ZIP or is missing a listed ZIP")
    for item in artifacts:
        if not safe_artifact(item["path"]):
            raise ValueError("Unsafe archive path: " + item["path"])
        path = delivery.joinpath(*PurePosixPath(item["path"]).parts)
        if (path.is_symlink() or not path.is_file() or
                path.stat().st_size != item["bytes"] or
                path.stat().st_size > MAX_FILE_BYTES or
                sha256(path) != item["sha256"]):
            raise ValueError("Archive missing, oversized or mismatched: " + item["path"])
    if deep:
        from download_formal import verify_delivery
        verification = verify_delivery(delivery)
        if (verification["files_verified"] != 158664 or
                verification["artifacts"] != 191 or
                verification["status"] != "COMPLETE"):
            raise ValueError("Inner ZIP verification failed")
    evidence_file = analysis / "CLOUD_EVIDENCE.json"
    provenance_file = analysis / "ANALYSIS_PROVENANCE.json"
    provenance = read_json(provenance_file)
    evidence = read_json(evidence_file)
    if (sha256(evidence_file) != manifest["analysis_sha256"] or
            provenance["source_commit"] != EXPECTED_COMMIT or
            provenance["source_tree"] != EXPECTED_TREE or
            provenance["case_count"] != 357 or
            provenance["paired_contrast_count"] != 16 or
            provenance["analysis_files"]["CLOUD_EVIDENCE.json"]["sha256"] !=
            manifest["analysis_sha256"] or
            sha256(report_file) != provenance["report_sha256"]):
        raise ValueError("Analysis/provenance identity differs")
    if (evidence["expected_cases"] != 357 or evidence["recorded_cases"] != 357 or
            not evidence["all_case_identity_verified"] or
            len(evidence["cases"]) != 357 or
            Counter(x["group"] for x in evidence["cases"]) != EXPECTED_GROUPS or
            not all(x["record_status"] == "COMPLETED" and x["stop"] == "SUCCESS"
                    for x in evidence["cases"]) or
            not all(x["fixed_identity_status"] == "VERIFIED"
                    for x in evidence["cases"] if x["group"] in ("A", "B", "E")) or
            len(evidence["contrast_summary"]) != 16 or
            not all(x["complete_case_coverage"] for x in evidence["contrast_summary"])):
        raise ValueError("Analysis case or comparison coverage differs")
    for row in evidence["cases"]:
        if len(row["windows"]) != 4 or not all(
                window["start"]["status"] == "STATE_RECORDED" and
                window["end"]["status"] == "STATE_RECORDED" for window in row["windows"]):
            raise ValueError("Exact boundary state missing: " + row["case_id"])
    for group in ("D", "E"):
        if {x["training_seed"] for x in evidence["cases"] if x["group"] == group} != EXPECTED_SEEDS:
            raise ValueError("Policy seed coverage differs")
    if set(provenance["analysis_files"]) != \
       {p.name for p in analysis.iterdir() if p.is_file()} - {"ANALYSIS_PROVENANCE.json"}:
        raise ValueError("Analysis file inventory differs")
    for name, item in provenance["analysis_files"].items():
        path = analysis / name
        if (not path.is_file() or path.stat().st_size != item["size"] or
                sha256(path) != item["sha256"]):
            raise ValueError("Analysis file hash differs: " + name)
    source_manifest_file = ops / "package" / "source_manifest.json"
    source = read_json(source_manifest_file)
    formal_file = ops / "formal_manifest.json"
    formal = read_json(formal_file)
    plan_file = ops / "conference_full_plan.json"
    if (source["commit"] != EXPECTED_COMMIT or source["tree"] != EXPECTED_TREE or
            source["archive_sha256"] != manifest["source_archive_sha256"] or
            source["archive_bytes"] != manifest["source_archive_bytes"] or
            sha256(source_manifest_file) != manifest["source_manifest_sha256"] or
            source["plan_cases"] != 5 or
            source["plan_sha256"] != sha256(ops / "conference_pilot_plan.json") or
            formal["source_commit"] != EXPECTED_COMMIT or
            formal["case_count"] != 357 or
            len(formal["case_ids"]) != 357 or
            len(set(formal["case_ids"])) != 357 or
            formal["full_plan_sha256"] != sha256(plan_file) or
            sha256(plan_file) != manifest["full_plan_sha256"] or
            sha256(formal_file) != manifest["formal_manifest_sha256"]):
        raise ValueError("Frozen source and plan provenance differs")
    driver_file = ops / "local_analysis_snapshot" / "driver_summary.json"
    driver = read_json(driver_file)
    if (driver["status"] != "COMPLETE" or driver["completed_cases"] != 357 or
            driver["source_commit"] != EXPECTED_COMMIT or
            sha256(driver_file) != provenance["formal_driver_summary_sha256"]):
        raise ValueError("Driver summary differs")
    return manifest, evidence, provenance, driver


def stage(repo: Path, delivery: Path, analysis: Path, report_file: Path,
          ops: Path, deep: bool) -> Path:
    manifest, evidence, provenance, driver = validate(
        repo, delivery, analysis, report_file, ops, deep)
    repo = repo.resolve()
    target = repo / RESULT_REL
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    scratch = parent / (target.name + ".building-" + str(os.getpid()))
    if scratch.exists() or scratch.is_symlink():
        raise FileExistsError(scratch)
    scratch.mkdir()
    copied = []

    def add(source: Path, relative: Path, expected_sha: str | None = None,
            expected_size: int | None = None) -> None:
        result = checked_copy(source, scratch / relative, expected_sha, expected_size)
        result["path"] = relative.as_posix()
        copied.append(result)

    for name in ("DELIVERY_MANIFEST.json", "DELIVERY_MANIFEST.sha256"):
        add(delivery / name, Path("delivery") / name)
    for item in manifest["artifacts"]:
        relative = Path(*PurePosixPath(item["path"]).parts)
        add(delivery / relative, Path("delivery") / relative,
            item["sha256"], item["bytes"])
    for path in sorted(analysis.iterdir()):
        if path.is_file():
            if path.suffix.lower() in (".json", ".csv", ".md"):
                assert_no_literal_secret(path)
            add(path, Path("analysis") / path.name)
    assert_no_literal_secret(report_file)
    add(report_file, Path("FORMAL_REPORT_ZH.md"), provenance["report_sha256"])
    for name, source in (
        ("source_manifest.json", ops / "package" / "source_manifest.json"),
        ("formal_manifest.json", ops / "formal_manifest.json"),
        ("conference_full_plan.json", ops / "conference_full_plan.json"),
        ("conference_pilot_plan.json", ops / "conference_pilot_plan.json"),
        ("driver_summary.json", ops / "local_analysis_snapshot" / "driver_summary.json"),
    ):
        assert_no_literal_secret(source)
        add(source, Path("provenance") / name)
    for source in sorted(ops.iterdir()):
        if source.is_file() and source.suffix.lower() in (".py", ".sh", ".sbatch", ".md"):
            assert_no_literal_secret(source)
            add(source, Path("operations") / source.name)
    publisher = ops / "github_publish"
    for source in sorted(publisher.iterdir()):
        if source.is_file() and source.suffix.lower() in (".py", ".md"):
            assert_no_literal_secret(source)
            add(source, Path("publication_tools") / source.name)
    body = readme(evidence, manifest).encode("utf-8")
    with (scratch / "README_ZH.md").open("xb") as stream:
        stream.write(body)
    copied.append({"path": "README_ZH.md", "bytes": len(body),
                   "sha256": hashlib.sha256(body).hexdigest()})
    staged = {
        "schema": "conference-2091-github-staging/1",
        "source_commit": EXPECTED_COMMIT,
        "source_tree": EXPECTED_TREE,
        "delivery_manifest_sha256": sha256(delivery / "DELIVERY_MANIFEST.json"),
        "analysis_sha256": manifest["analysis_sha256"],
        "planned_cases": 357,
        "raw_logical_files": manifest["file_count"],
        "archives": manifest["artifact_count"],
        "copied_files": len(copied),
        "files": sorted(copied, key=lambda item: item["path"]),
    }
    staging_file = scratch / "STAGED_FILES.json"
    with staging_file.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(staged, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    # The final rename publishes a complete local evidence directory at once.
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    scratch.rename(target)
    print(json.dumps({"target": str(target), "archives": manifest["artifact_count"],
                      "raw_files": manifest["file_count"],
                      "staged_files": len(copied) + 1}, ensure_ascii=False))
    return target


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--delivery", type=Path, required=True)
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--ops", type=Path, required=True)
    ap.add_argument("--skip-inner-check", action="store_true",
                    help="Only when download_formal.py already verified all ZIP members")
    args = ap.parse_args()
    stage(args.repo, args.delivery, args.analysis, args.report, args.ops,
          deep=not args.skip_inner_check)


if __name__ == "__main__":
    main()
