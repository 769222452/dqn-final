"""Read-only, complete-label diagnostics for the frozen V4P/1 experiment.

No project module is imported. No flight, fit, selector update, or source change
is performed. Only derived files under plan/report/label_diagnostics are written.
All 128 states and all 2048 finite, completed outcome records must verify first.
Run --self-test to check arithmetic on synthetic data without reading the run.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

DEFAULT_REPO = Path(r"E:\work\target-rl-plan-20261201")
REL_PLAN = Path("runs/v4p_plan_20261201/F8D2000B/plan")
EXPECTED_COMMIT = "5f29824"
EXPECTED_IDENTITY = "ecaed686163f9f9883cb24e82c8d8de34ddd4a9b9e330df6fe83360ba71c0270"
TIMES = (0., 300., 600., 900.)
AIMS = (-5., 0., 5., 10.)
BRAKES = ((1000., 25.), (800., 25.), (800., 0.), (600., 0.))
PLANS = [dict(aim_D_km=a, t_brake=tb, v_brake=vb) for a in AIMS for tb, vb in BRAKES]
BASE = 4
SUBSETS = {
    "base": [BASE],
    "aim_only": [i for i, p in enumerate(PLANS)
                 if (p["t_brake"], p["v_brake"]) == BRAKES[0]],
    "brake_only": [i for i, p in enumerate(PLANS) if p["aim_D_km"] == 0.],
    "all_16": list(range(16)),
}
ZH = {"base": "原规则", "aim_only": "只调整航程偏置", "brake_only": "只调整制动条件", "all_16": "全部16计划"}
WARNING = ("逐状态事后已测最优诊断；基准前缀相同，选定计划持续到终点。"
           "不同时刻的收益不能相加，不能视为部署策略的闭环收益，不据此调整任何选择器。")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Non-finite or missing numeric outcome {description}: {value!r}")
    return float(value)


def boolean(value, description):
    if not isinstance(value, bool):
        raise ValueError(f"Missing or non-boolean outcome {description}: {value!r}")
    return value


def mean(values):
    values = list(values)
    return math.fsum(values)/len(values) if values else None


def _record_file(path, repo, manifest):
    path = Path(path)
    manifest[path.relative_to(repo).as_posix()] = dict(bytes=path.stat().st_size, sha256=sha(path))


def load_verified_complete(repo):
    """Read immutable raw records, independently verify hashes and JSONL export."""
    repo = Path(repo).resolve()
    root = repo/REL_PLAN
    input_files = {}
    identity_path = root/"identity.json"
    identity = read(identity_path)
    if identity.get("schema") != "plan-experiment/1":
        raise ValueError("Unexpected experiment identity schema")
    if identity.get("id") != digest({k: v for k, v in identity.items() if k != "id"}):
        raise ValueError("Experiment identity content hash mismatch")
    if identity["id"] != EXPECTED_IDENTITY:
        raise ValueError(f"Expected frozen experiment {EXPECTED_IDENTITY}; found {identity['id']}")
    if not identity["source"]["commit"].startswith(EXPECTED_COMMIT):
        raise ValueError("Wrong frozen source commit")
    if identity["plans"] != PLANS or identity["protocol"]["times"] != list(TIMES) or identity["protocol"]["base"] != BASE:
        raise ValueError("Frozen plan/time/base definitions disagree")
    if len(identity["training_cases"]) != 32:
        raise ValueError("Expected all 32 training scenarios")
    if len({c["scenario"]["seed"] for c in identity["training_cases"]}) != 32:
        raise ValueError("Repeated disturbance scenarios are not this protocol")
    _record_file(identity_path, repo, input_files)
    stored_identity = root/"store"/"identity.json"
    if canonical(read(stored_identity)) != canonical(identity):
        raise ValueError("Store identity differs from experiment identity")
    _record_file(stored_identity, repo, input_files)
    store_path = root/"store"/"store.json"
    if read(store_path) != dict(schema="plan-record/1", identity=identity["id"], plan_count=16):
        raise ValueError("Store header differs")
    _record_file(store_path, repo, input_files)
    expected_keys = {(c, t) for c in range(32) for t in TIMES}
    discovered = {}
    for path in sorted((root/"store"/"states").glob("*/state.json")):
        state = read(path)
        key = (state.get("case"), state.get("t"))
        if key in discovered:
            raise ValueError(f"Duplicate state record {key}")
        discovered[key] = (path, state)
    if set(discovered) != expected_keys:
        raise ValueError(f"Incomplete state grid: missing={sorted(expected_keys-set(discovered))}; "
                         f"unexpected={sorted(set(discovered)-expected_keys)}")
    rows, expected_export = [], {}
    for case, t in sorted(expected_keys):
        key = (case, t)
        path, state = discovered[key]
        expected_folder = digest(dict(case=case, t=float(t)))
        if path.parent.name != expected_folder:
            raise ValueError(f"State folder hash mismatch {key}")
        if (state.get("schema") != "plan-record/1" or state.get("identity") != identity["id"] or
                state.get("expected_plans") != list(range(16)) or
                state.get("state_sha256") != digest({k: v for k, v in state.items() if k != "state_sha256"})):
            raise ValueError(f"State content/identity mismatch {key}")
        if state.get("snapshot_hash") != digest(dict(snapshot=state["checkpoint"])):
            raise ValueError(f"State checkpoint hash mismatch {key}")
        if not state.get("reachable"):
            raise ValueError(f"State {key} is unreachable, not a complete 16-plan measured comparison; no invented outcomes")
        _record_file(path, repo, input_files)
        expected_plan_names = {f"plan_{p:02d}.json" for p in range(16)}
        actual_plan_names = {p.name for p in path.parent.glob("plan_*.json")}
        if actual_plan_names != expected_plan_names:
            raise ValueError(f"Incomplete candidate coverage at {key}: missing={sorted(expected_plan_names-actual_plan_names)}; "
                             f"unexpected={sorted(actual_plan_names-expected_plan_names)}")
        for plan in range(16):
            item_path = path.parent/f"plan_{plan:02d}.json"
            item = read(item_path)
            if (item.get("schema") != "plan-record/1" or item.get("identity") != identity["id"] or
                    item.get("case") != case or item.get("t") != t or item.get("plan") != plan or
                    item.get("snapshot_hash") != state["snapshot_hash"] or
                    item.get("row_sha256") != digest(item.get("row"))):
                raise ValueError(f"Label content/identity mismatch {(case, t, plan)}")
            if item.get("status") != "completed":
                raise ValueError(f"Non-completed candidate {(case, t, plan)}: {item.get('status')}; no partial-data analysis")
            row = item["row"]
            if row.get("features") != state.get("features"):
                raise ValueError(f"Candidate features do not share the registered state {(case, t, plan)}")
            for name in ("G_end", "dD", "dV", "wall_s"):
                finite(row.get(name), f"{(case, t, plan)}.{name}")
            for name in ("hit", "failed", "total_failure", "physical_violation"):
                boolean(row.get(name), f"{(case, t, plan)}.{name}")
            if not row.get("failure_category") or not row.get("reason"):
                raise ValueError(f"Missing failure/outcome classification {(case, t, plan)}")
            copied = dict(row, case=case, t=t, plan=plan,
                          snapshot_hash=state["snapshot_hash"], record_status=item["status"])
            if ("case" in row and row["case"] != case) or ("t" in row and row["t"] != t) or ("plan" in row and row["plan"] != plan):
                raise ValueError(f"Raw row key disagrees with record header {(case, t, plan)}")
            rows.append(copied)
            expected_export[(case, t, plan)] = copied
            _record_file(item_path, repo, input_files)
    export_path = root/"plan_labels.jsonl"
    # The final labels stage writes this only after collecting all scheduled items.
    if not export_path.is_file():
        raise ValueError("Final plan_labels.jsonl export is absent; wait for the label stage to finish")
    exported = {}
    for lineno, line in enumerate(export_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        key = (record.get("case"), record.get("t"), record.get("plan"))
        if key in exported:
            raise ValueError(f"Duplicate exported label at line {lineno}: {key}")
        exported[key] = record
    if set(exported) != set(expected_export):
        raise ValueError(f"Final export is incomplete: {len(exported)}/2048 unique rows")
    for key in expected_export:
        if canonical(exported[key]) != canonical(expected_export[key]):
            raise ValueError(f"Export/raw-record mismatch at {key}")
    _record_file(export_path, repo, input_files)
    return identity, rows, input_files


def best_record(by_plan, candidates):
    # Exact G ties prefer BASE, then the smallest plan index. No tolerance or new criterion.
    return max((by_plan[p] for p in candidates),
               key=lambda r: (r["G_end"], r["plan"] == BASE, -r["plan"]))


def _is_failure(row):
    return bool(row["total_failure"] or row["failed"])


def _counts(rows, field):
    return dict(sorted(Counter(str(r[field]) for r in rows).items()))


def calculate(rows, *, expected_cases=32):
    """Pure arithmetic; requires the complete grid and preserves every record."""
    expected = {(c, t, p) for c in range(expected_cases) for t in TIMES for p in range(16)}
    keyed = {(r["case"], r["t"], r["plan"]): r for r in rows}
    if len(keyed) != len(rows) or set(keyed) != expected:
        raise ValueError("Cannot analyse a partial, repeated, or unexpected label grid")
    for row in rows:
        finite(row["G_end"], "G_end")
    states, aggregates, attribution = [], [], []
    for t in TIMES:
        picked = {name: [] for name in SUBSETS}
        for case in range(expected_cases):
            by_plan = {p: keyed[(case, t, p)] for p in range(16)}
            base = by_plan[BASE]
            for name, candidates in SUBSETS.items():
                row = best_record(by_plan, candidates)
                picked[name].append(row)
                states.append(dict(case=case, t=t, diagnostic=name, label=ZH[name],
                                   candidates=candidates, candidate_count=len(candidates),
                                   recorded_candidates=len(candidates), base_plan=BASE,
                                   chosen_plan=row["plan"], G=row["G_end"], base_G=base["G_end"],
                                   gain=row["G_end"]-base["G_end"], hit=row["hit"], base_hit=base["hit"],
                                   hit_gained=bool(row["hit"] and not base["hit"]),
                                   hit_lost=bool(base["hit"] and not row["hit"]),
                                   failure_category=row["failure_category"], failure=_is_failure(row),
                                   physical_violation=row["physical_violation"], reason=row["reason"],
                                   dD_km=row["dD"], dV_mps=row["dV"], wall_s=row["wall_s"]))
        base_rows = picked["base"]
        full_gain = mean(r["G_end"]-b["G_end"] for r, b in zip(picked["all_16"], base_rows))
        for name, candidates in SUBSETS.items():
            selected = picked[name]
            measured = [keyed[(c, t, p)] for c in range(expected_cases) for p in candidates]
            gains = [r["G_end"]-b["G_end"] for r, b in zip(selected, base_rows)]
            aggregates.append(dict(t=t, diagnostic=name, label=ZH[name], states=expected_cases,
                candidate_plans=candidates, candidate_plans_per_state=len(candidates),
                measured_candidates=len(measured), expected_candidates=expected_cases*len(candidates),
                candidate_coverage_fraction=1.,
                mean_G=mean(r["G_end"] for r in selected), base_mean_G=mean(r["G_end"] for r in base_rows),
                mean_gain_vs_base=mean(gains), gain_over_full_space_fraction=mean(gains)/full_gain if full_gain > 0. else None,
                improved_states=sum(g > 0. for g in gains), selected_base=sum(r["plan"] == BASE for r in selected),
                hits=sum(r["hit"] for r in selected), base_hits=sum(r["hit"] for r in base_rows),
                hits_gained=sum(r["hit"] and not b["hit"] for r, b in zip(selected, base_rows)),
                hits_lost=sum(b["hit"] and not r["hit"] for r, b in zip(selected, base_rows)),
                selected_failures=sum(_is_failure(r) for r in selected),
                selected_physical_violations=sum(r["physical_violation"] for r in selected),
                selected_failure_categories=_counts([r for r in selected if _is_failure(r)], "failure_category"),
                selected_outcome_categories=_counts(selected, "failure_category"),
                measured_failures=sum(_is_failure(r) for r in measured),
                measured_physical_violations=sum(r["physical_violation"] for r in measured),
                measured_failure_categories=_counts([r for r in measured if _is_failure(r)], "failure_category"),
                measured_failure_reasons=_counts([r for r in measured if _is_failure(r)], "reason")))
        aim, brake, full = picked["aim_only"], picked["brake_only"], picked["all_16"]
        extra = [f["G_end"]-max(a["G_end"], b["G_end"]) for a, b, f in zip(aim, brake, full)]
        attribution.append(dict(t=t, states=expected_cases,
            aim_better_than_brake_states=sum(a["G_end"] > b["G_end"] for a, b in zip(aim, brake)),
            brake_better_than_aim_states=sum(b["G_end"] > a["G_end"] for a, b in zip(aim, brake)),
            equal_states=sum(a["G_end"] == b["G_end"] for a, b in zip(aim, brake)),
            full_strictly_better_than_either_single_factor_states=sum(v > 0. for v in extra),
            mean_extra_full_gain_over_best_single_factor=mean(extra),
            note="Subset-headroom comparison; not an additive causal contribution decomposition."))
    outcome_rows = []
    for row in sorted(rows, key=lambda r: (r["case"], r["t"], r["plan"])):
        entry = {key: row.get(key) for key in ("case", "t", "plan", "record_status", "reason", "failure_category",
                  "physical_violation", "failed", "total_failure", "hit", "G_end", "dD", "dV", "wall_s",
                  "violated_constraints", "min_margin", "evidence_path", "evidence_sha256")}
        entry.update(PLANS[row["plan"]])
        entry["actual_physical_violation"] = row["physical_violation"]
        entry["analysis_failure"] = _is_failure(row)
        outcome_rows.append(entry)
    return dict(schema="plan-label-subspace-diagnostics/1", warning=WARNING,
                tie_rule="Exact maximum G; ties BASE first, then smallest plan index; no retuning.",
                states=expected_cases*len(TIMES), labels=len(rows), subsets=SUBSETS,
                by_time=aggregates, attribution=attribution, state_comparisons=states,
                outcomes=outcome_rows, failed_labels=[r for r in outcome_rows if r["analysis_failure"]],
                non_hit_labels=[r for r in outcome_rows if not r["hit"]],
                overall_outcome_categories=_counts(rows, "failure_category"),
                overall_failure_categories=_counts([r for r in rows if _is_failure(r)], "failure_category"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8")


def csv_bytes(rows, empty_fields=()):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or list(empty_fields)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode("utf-8-sig")


def report_markdown(result, provenance):
    lines = ["# 计划标签子空间诊断", "", WARNING, "",
        f"冻结源码：`{provenance['source_commit']}`；实验身份：`{provenance['experiment_identity']}`。",
        f"已验证全部 **{result['states']} 个状态、{result['labels']} 条计划结果**。所有失败保留。", "",
        "四种比较均包含原规则。只改航程偏置固定原制动 `(1000 s, 25 m/s)`；只改制动固定航程偏置 `0 km`。",
        "表中最优计划是在看过同状态全部候选真实回报后选出的诊断上界，不是可在线实现的策略成绩。", "",
        "| 时刻/s | 候选空间 | 候选数/状态 | 平均G | 相对原规则增益 | 命中 | 增加/损失 | 所选失败 | 实际越限 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["by_time"]:
        lines.append(f"| {row['t']:.0f} | {row['label']} | {row['candidate_plans_per_state']} | {row['mean_G']:.6f} | "
                     f"{row['mean_gain_vs_base']:+.6f} | {row['hits']}/{row['states']} | {row['hits_gained']}/{row['hits_lost']} | "
                     f"{row['selected_failures']} | {row['selected_physical_violations']} |")
    lines += ["", "## 航程偏置与制动的诊断比较", "",
        "只调一个因子的可恢复空间与全部16计划分别比较；两者可能有交互，不能把单因子增益相加归因。", "",
        "| 时刻/s | 偏置上界更好/状态 | 制动上界更好/状态 | 相同/状态 | 联合空间严格优于两者/状态 | 联合额外平均G |",
        "|---:|---:|---:|---:|---:|---:|"]
    for row in result["attribution"]:
        lines.append(f"| {row['t']:.0f} | {row['aim_better_than_brake_states']} | {row['brake_better_than_aim_states']} | "
                     f"{row['equal_states']} | {row['full_strictly_better_than_either_single_factor_states']} | "
                     f"{row['mean_extra_full_gain_over_best_single_factor']:.6f} |")
    lines += ["", "## 覆盖与失败", "",
        "所有子空间的候选记录覆盖率均为100%；认证拒绝、执行拒绝、模型域退出与真实越限按原记录分别报告。",
        f"全部 {result['labels']} 条结果中，失败标签 {len(result['failed_labels'])} 条；未命中 {len(result['non_hit_labels'])} 条（含正常完成但未命中）。",
        "`failed_labels.csv` 只含 `failed` 或 `total_failure` 为真的失败；`non_hit_labels.csv` 另外保留正常未命中。", "",
        "| 全部标签结果类别 | 数量 |", "|---|---:|"]
    for key, value in result["overall_outcome_categories"].items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "逐时刻候选失败分类、原始原因以及所选计划分类见 `summary.json` 和 `by_time.csv`。",
        "`all_labels.csv` 保留全部结果；`state_comparisons.csv` 保留全部逐状态上界选择；各标签的原始证据路径和SHA保留在表内。", "",
        "## 可重复性", "", f"工具 SHA-256：`{provenance['tool_sha256']}`。",
        "输入文件的路径、大小与SHA见 `input_manifest.json`；实验身份全文见 `experiment_identity.json`；输出校验见 `SHA256SUMS`。", "",
        "PowerShell 命令：", "", "```powershell", provenance["reproduce_command"], "```", "",
        "脚本不导入项目模块、不运行飞行、不拟合网络、不改变选择器或源码。正式结果不完整时拒绝产生本报告。", ""]
    return "\n".join(lines).encode("utf-8")


def verify_existing(out, provenance_key):
    prov = read(out/"PROVENANCE.json")
    if prov.get("provenance_key") != provenance_key:
        raise ValueError(f"Existing diagnostics have different inputs/tool identity; preserved: {out}")
    expected = set()
    for line in (out/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected_sha, relative = line.split("  ", 1)
        path = (out/relative).resolve()
        if not path.is_relative_to(out.resolve()) or sha(path) != expected_sha:
            raise ValueError(f"Existing output hash mismatch: {relative}")
        expected.add(relative)
    actual = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    if actual != expected | {"SHA256SUMS"}:
        raise ValueError("Unexpected/missing existing diagnostic files")
    return prov


def publish(repo, identity, result, input_files):
    repo = Path(repo).resolve()
    out = repo/REL_PLAN/"report"/"label_diagnostics"
    tool = Path(__file__).resolve()
    provenance_key = digest(dict(experiment_identity=identity["id"], inputs=input_files,
                                 tool_sha256=sha(tool), subsets=SUBSETS,
                                 tie_rule=result["tie_rule"], warning=WARNING))
    if out.exists():
        verify_existing(out, provenance_key)
        print(json.dumps(dict(status="EXISTING_VERIFIED", output=str(out), labels=result["labels"]), ensure_ascii=False))
        return
    command = f'& "{repo / ".venv/Scripts/python.exe"}" -B "{tool}" --repo "{repo}"'
    provenance = dict(schema="plan-label-diagnostics-provenance/1", provenance_key=provenance_key,
        created_utc=datetime.now(timezone.utc).isoformat(), experiment_identity=identity["id"],
        source_commit=identity["source"]["commit"], tool_path=str(tool), tool_sha256=sha(tool),
        python=sys.version, interpreter=sys.executable, platform=platform.platform(),
        input_manifest_sha256=digest(input_files), reproduce_command=command,
        read_only_inputs=True, changes_to_science_or_selectors=False, warning=WARNING)
    summary = {k: v for k, v in result.items() if k not in ("state_comparisons", "outcomes", "failed_labels", "non_hit_labels")}
    summary.update(failed_label_count=len(result["failed_labels"]), non_hit_label_count=len(result["non_hit_labels"]))
    fields = tuple(result["outcomes"][0])
    files = {
        "PROVENANCE.json": json_bytes(provenance),
        "experiment_identity.json": json_bytes(identity),
        "input_manifest.json": json_bytes(input_files),
        "summary.json": json_bytes(summary),
        "by_time.csv": csv_bytes(result["by_time"]),
        "factor_comparison.csv": csv_bytes(result["attribution"]),
        "state_comparisons.csv": csv_bytes(result["state_comparisons"]),
        "all_labels.csv": csv_bytes(result["outcomes"], fields),
        "failed_labels.csv": csv_bytes(result["failed_labels"], fields),
        "non_hit_labels.csv": csv_bytes(result["non_hit_labels"], fields),
        "LABEL_DIAGNOSTICS_ZH.md": report_markdown(result, provenance),
        "label_diagnostics.py": tool.read_bytes(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish once only after validation and all derived files are complete.
    staging = Path(tempfile.mkdtemp(prefix=".label_diagnostics_", dir=out.parent))
    for name, content in files.items():
        (staging/name).write_bytes(content)
    sums = "".join(f"{sha(staging/name)}  {name}\n" for name in sorted(files))
    (staging/"SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    try:
        os.rename(staging, out)
    except OSError:
        # Preserve a complete unpublished derivation on error; never remove raw inputs or existing output.
        raise RuntimeError(f"Publication failed; complete derivation preserved at {staging}")
    verify_existing(out, provenance_key)
    print(json.dumps(dict(status="COMPLETED", output=str(out), labels=result["labels"],
                         failures=len(result["failed_labels"]), non_hits=len(result["non_hit_labels"]),
                         sha256s_verified=True), ensure_ascii=False))


def self_test():
    """Only synthetic records in memory. No project input or formal output read/written."""
    rows = []
    for case in range(2):
        for t in TIMES:
            for plan in range(16):
                value = -2.
                if plan == BASE:
                    value = -1.
                if case == 0 and plan == 8:
                    value = -.5              # aim-only gain 0.5
                if case == 0 and plan == 5:
                    value = -.75             # brake-only gain 0.25
                if case == 0 and plan == 9:
                    value = 1.               # combined gain 2
                if case == 1 and plan == 5:
                    value = 1.               # brake-only & combined gain 2
                failed = plan == 15
                if failed:
                    value = -4.
                rows.append(dict(case=case, t=t, plan=plan, G_end=value, dD=0. if value == 1. else 10.,
                    dV=0., failed=failed, total_failure=failed, hit=value == 1., physical_violation=failed and case == 0,
                    failure_category=("PHYSICAL_CONSTRAINT_VIOLATION" if case == 0 else "CERTIFICATION_REJECTED") if failed
                                     else ("COMPLETED_HIT" if value == 1. else "COMPLETED_MISS"),
                    reason="TRUTH_VIOLATION" if failed and case == 0 else "NOT_CERTIFIED" if failed else "END",
                    record_status="completed", wall_s=2., violated_constraints=["load"] if failed and case == 0 else []))
    result = calculate(rows, expected_cases=2)
    zero = {r["diagnostic"]: r for r in result["by_time"] if r["t"] == 0.}
    assert zero["base"]["mean_G"] == -1.
    assert zero["aim_only"]["mean_gain_vs_base"] == .25
    assert zero["brake_only"]["mean_gain_vs_base"] == 1.125
    assert zero["all_16"]["mean_gain_vs_base"] == 2.
    assert zero["all_16"]["hits_gained"] == 2 and zero["all_16"]["hits_lost"] == 0
    assert zero["all_16"]["measured_failures"] == 2 and zero["all_16"]["measured_physical_violations"] == 1
    assert zero["all_16"]["measured_candidates"] == 32 and zero["aim_only"]["measured_candidates"] == 8
    assert result["attribution"][0]["mean_extra_full_gain_over_best_single_factor"] == .75
    assert len(result["failed_labels"]) == 8 and result["labels"] == 128
    for broken in (rows[:-1], rows+[rows[0]]):
        try:
            calculate(broken, expected_cases=2)
        except ValueError:
            pass
        else:
            raise AssertionError("Partial/duplicate synthetic grid should be rejected")
    same = {p: dict(rows[p], G_end=-1.) for p in range(16)}
    assert best_record(same, list(range(16)))["plan"] == BASE
    print(json.dumps(dict(status="SYNTHETIC_SELF_TEST_PASS", scenarios=2, states=8, labels=128,
                         checks=["subset_arithmetic", "hit_gain_loss", "failure_vs_physical", "candidate_coverage",
                                 "combined_extra", "partial_duplicate_refusal", "base_tie_preference"],
                         formal_inputs_read=False, files_written=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    identity, rows, inputs_manifest = load_verified_complete(args.repo)
    result = calculate(rows)
    # Retain the true scenario seed in every per-label/per-state table, without using it for selection.
    seeds = {i: c["scenario"]["seed"] for i, c in enumerate(identity["training_cases"])}
    for table in ("state_comparisons", "outcomes", "failed_labels", "non_hit_labels"):
        for row in result[table]:
            row["scenario_seed"] = seeds[row["case"]]
    publish(args.repo, identity, result, inputs_manifest)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"LABEL_DIAGNOSTICS_REFUSED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
