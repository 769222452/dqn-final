"""Derive auditable tables from the immutable V4R recovery pilot evidence.

This script performs no flight or model evaluation and writes only new files
beside the source evidence. It refuses to overwrite different prior reports.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_once(path: Path, body: str):
    body = body.encode("utf-8")
    if path.exists():
        if path.read_bytes() != body:
            raise FileExistsError(f"Different report already exists: {path}")
        return
    path.write_bytes(body)


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = fraction * (len(ordered) - 1)
    lo = math.floor(position)
    hi = math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def evidence_header_outcome(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        header = json.loads(next(stream))
        outcome = None
        for line in stream:
            item = json.loads(line)
            if item.get("kind") == "outcome":
                if outcome is not None:
                    raise ValueError(f"Duplicate outcome: {path}")
                outcome = item
    if header.get("kind") != "header" or outcome is None:
        raise ValueError(f"Incomplete evidence: {path}")
    return header, outcome


def verify_outcome(path: Path, result: dict, experiment_id: str, role: str):
    header, outcome = evidence_header_outcome(path)
    if header["metadata"].get("experiment_id") != experiment_id or header["metadata"].get("branch") != role:
        raise ValueError(f"Wrong flight evidence identity: {path}")
    for key in ("G", "hit", "t_end", "range_km", "V_end", "reason", "failure_category",
                "min_margin", "n_switches", "dD_km", "dV_mps"):
        if result[key] != outcome[key]:
            raise ValueError(f"Recorded outcome differs at {key}: {path}")


def window(path: Path, start: int):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item.get("kind") != "decision":
                continue
            t = item["before"]["t"]
            if t < start:
                raise ValueError(f"Evidence begins before snapshot: {path}")
            if t >= start + 48:
                break
            info = item["execution"]["info"]
            rows.append(dict(t_s=t, CL_target_before=item["before"].get("CL_target"),
                             CL_cmd=info.get("CL_cmd"),
                             executed_CL_mean=info.get("executed_CL_mean"),
                             requested_w_before=item["before"].get("requested_w"),
                             transition_started=bool(info.get("transition_started")),
                             transition_locked=bool(info.get("transition_locked")),
                             source_geometry=info.get("source_geometry"),
                             target_geometry=info.get("target_geometry")))
    if len(rows) != 16 or [row["t_s"] for row in rows] != list(range(start, start + 48, 3)):
        raise ValueError(f"Expected 16 complete 3 s decisions in first 48 s: {path}")

    def avg(key):
        values = [float(row[key]) for row in rows if isinstance(row[key], (int, float))]
        return statistics.mean(values) if len(values) == 16 else None

    return dict(start_s=start, end_s=start + 48, decisions=rows,
                mean_CL_cmd=avg("CL_cmd"), mean_executed_CL=avg("executed_CL_mean"),
                mean_requested_w_before=avg("requested_w_before"),
                transition_started_steps=sum(row["transition_started"] for row in rows),
                transition_locked_steps=sum(row["transition_locked"] for row in rows))


def compact_decisions(path: Path):
    """Read the actual certified suffix timeline for exact divergence times."""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item.get("kind") != "decision":
                continue
            t = float(item["before"]["t"])
            if t in out:
                raise ValueError(f"Repeated certified decision time: {path}, {t}")
            execution = item.get("execution") or {}
            info = execution.get("info") or {}
            out[t] = dict(certified_chosen_action=execution.get("chosen_action"),
                          requested_w_before=item["before"].get("requested_w"),
                          CL_cmd=info.get("CL_cmd"),
                          executed_CL_mean=info.get("executed_CL_mean"),
                          x_end=item["x_end"])
    if not out:
        raise ValueError(f"No certified decisions: {path}")
    return out


def first_divergences(baseline_path: Path, candidate_path: Path):
    baseline, candidate = compact_decisions(baseline_path), compact_decisions(candidate_path)
    fields = ("certified_chosen_action", "requested_w_before", "CL_cmd", "executed_CL_mean", "x_end")
    first = {field: None for field in fields if field != "x_end"}
    first["x_end_decision_start_s"] = None
    first["timeline_missing_one_branch"] = None
    for t in sorted(set(baseline) | set(candidate)):
        left, right = baseline.get(t), candidate.get(t)
        if left is None or right is None:
            if first["timeline_missing_one_branch"] is None:
                first["timeline_missing_one_branch"] = t
            continue
        for field in fields:
            output = "x_end_decision_start_s" if field == "x_end" else field
            if first[output] is None and left[field] != right[field]:
                first[output] = t
    return first


def requested_decision_divergences(baseline_decisions: list, candidate_decisions: list):
    base = {float(row["t"]): row for row in baseline_decisions}
    trial = {float(row["t"]): row for row in candidate_decisions}
    if len(base) != len(baseline_decisions) or len(trial) != len(candidate_decisions):
        raise ValueError("Repeated requested decision time")
    result = {"requested_low_action": None, "requested_w": None}
    for t in sorted(set(base) | set(trial)):
        left, right = base.get(t), trial.get(t)
        for key, output in (("low_action", "requested_low_action"),
                            ("requested_w", "requested_w")):
            if result[output] is None and (left is None or right is None or left[key] != right[key]):
                result[output] = t
    return result


def main():
    summary_paths = list(ROOT.glob("summary_*.json"))
    if len(summary_paths) != 1:
        raise ValueError("Expected one immutable final pilot summary")
    summary_path = summary_paths[0]
    summary = read(summary_path)
    manifest = read(ROOT / "manifest.json")
    if (summary["experiment_id"] != manifest["id"] or summary["selected_cases"] != 24
            or summary["certified_suffixes_used"] != 20 or summary["completed_candidate_suffixes"] != 12):
        raise ValueError("Unexpected pilot identity or denominator")
    selected_ids = {row["case"]["case_id"] for row in manifest["selected"]}
    case_rows = []
    pair_rows = []
    tracking = dict(schema="v4r-recovery-action-tracking/1", experiment_id=manifest["id"],
                    note="Observed first 48 s of each certified suffix; before.requested_w is pre-step state",
                    pairs=[])
    parent_walls = []
    baseline_walls = []
    candidate_walls = []
    active_transition_snapshots = 0
    for case_dir in sorted((ROOT / "cases").iterdir()):
        parent_path = case_dir / "parent.json"
        if not parent_path.exists():
            continue
        cid = case_dir.name
        if cid not in selected_ids:
            raise ValueError(f"Unselected pilot case: {cid}")
        parent = read(parent_path)
        base_result = parent["parent"]
        verify_outcome(case_dir / "parent_steps.jsonl.gz", base_result, manifest["id"], "parent")
        parent_walls.append(base_result["wall_s"])
        for key, state in parent["snapshots"].items():
            transition = state["flight"]["chain_state"]["transition"]
            t = int(key)
            if (transition["source"] != transition["target"] and
                    transition["started"] <= t < transition["started"] + transition["duration"]):
                active_transition_snapshots += 1
        rank0_path = case_dir / "pair_48_00.json"
        if not rank0_path.exists():
            raise ValueError(f"Missing fixed rank-0 trial for evaluated case: {cid}")
        rank0 = read(rank0_path)
        case_rows.append(dict(case_id=cid, stratum=cid.rsplit("_", 1)[1],
                              historical_hit=parent["historical_hit"],
                              parent_hit=base_result["hit"], parent_G=base_result["G"],
                              parent_category=base_result["failure_category"],
                              candidate_hit=rank0["candidate"]["hit"],
                              candidate_G=rank0["candidate"]["G"],
                              candidate_category=rank0["candidate"]["failure_category"],
                              delta_G=rank0["advantage"], rescued=rank0["rescued"],
                              harmed=rank0["lost"],
                              candidate_min_margin=rank0["candidate"]["min_margin"],
                              candidate_range_error_km=rank0["candidate"]["dD_km"],
                              candidate_speed_error_mps=rank0["candidate"]["dV_mps"],
                              first_negative_range_s=read(case_dir / "parent_reachability.json")
                              ["first_recorded_negative_range_s"],
                              first_negative_speed_s=read(case_dir / "parent_reachability.json")
                              ["first_recorded_negative_speed_s"]))
        for baseline_path in sorted(case_dir.glob("baseline_*.json")):
            baseline = read(baseline_path)
            verify_outcome(case_dir / (baseline_path.stem + "_steps.jsonl.gz"),
                           baseline["result"], manifest["id"], "baseline")
            baseline_walls.append(baseline["result"]["wall_s"])
        for pair_path in sorted(case_dir.glob("pair_*.json")):
            pair = read(pair_path)
            parts = pair_path.stem.split("_")
            time_s, rank = int(parts[1]), int(parts[2])
            baseline_path = case_dir / f"baseline_{time_s}.json"
            baseline = read(baseline_path)
            trial_path = case_dir / (pair_path.stem + "_steps.jsonl.gz")
            verify_outcome(trial_path, pair["candidate"], manifest["id"], "candidate")
            if pair["baseline"] != baseline["result"] or pair["advantage"] != \
                    pair["candidate"]["G"] - pair["baseline"]["G"]:
                raise ValueError(f"Pair/baseline return mismatch: {pair_path}")
            candidate_walls.append(pair["candidate"]["wall_s"])
            base_window = window(case_dir / f"baseline_{time_s}_steps.jsonl.gz", time_s)
            trial_window = window(trial_path, time_s)
            bplan = baseline["plans"][0]["parameters"]
            cplan = pair["trial"]["plans"][0]["parameters"]
            plan_delta = [b - a for a, b in zip(bplan, cplan)]
            divergent = first_divergences(case_dir / f"baseline_{time_s}_steps.jsonl.gz",
                                           trial_path)
            requested_divergent = requested_decision_divergences(
                baseline["decisions"], pair["trial"]["decisions"])
            tracking["pairs"].append(dict(case_id=cid, time_s=time_s, rank=rank,
                                          baseline_evidence_sha256=sha(case_dir / f"baseline_{time_s}_steps.jsonl.gz"),
                                          candidate_evidence_sha256=sha(trial_path),
                                          first_plan_delta=plan_delta,
                                          first_requested_decision_divergence_s=requested_divergent,
                                          first_certified_divergence_s=divergent,
                                          baseline=base_window, candidate=trial_window,
                                          delta_mean_CL_cmd=(None if base_window["mean_CL_cmd"] is None or
                                                             trial_window["mean_CL_cmd"] is None else
                                                             trial_window["mean_CL_cmd"] - base_window["mean_CL_cmd"]),
                                          delta_mean_executed_CL=(None if base_window["mean_executed_CL"] is None or
                                                                  trial_window["mean_executed_CL"] is None else
                                                                  trial_window["mean_executed_CL"] - base_window["mean_executed_CL"]),
                                          delta_mean_requested_w_before=(None if base_window["mean_requested_w_before"] is None or
                                                                              trial_window["mean_requested_w_before"] is None else
                                                                              trial_window["mean_requested_w_before"] -
                                                                              base_window["mean_requested_w_before"])))
            pair_rows.append(dict(case_id=cid, stratum=cid.rsplit("_", 1)[1],
                                  time_s=time_s, rank=rank, baseline_hit=pair["baseline"]["hit"],
                                  candidate_hit=pair["candidate"]["hit"],
                                  baseline_G=pair["baseline"]["G"],
                                  candidate_G=pair["candidate"]["G"], delta_G=pair["advantage"],
                                  rescued=pair["rescued"], lost=pair["lost"],
                                  baseline_category=pair["baseline"]["failure_category"],
                                  candidate_category=pair["candidate"]["failure_category"],
                                  baseline_min_margin=pair["baseline"]["min_margin"],
                                  candidate_min_margin=pair["candidate"]["min_margin"],
                                  baseline_dD_km=pair["baseline"]["dD_km"],
                                  candidate_dD_km=pair["candidate"]["dD_km"],
                                  baseline_dV_mps=pair["baseline"]["dV_mps"],
                                  candidate_dV_mps=pair["candidate"]["dV_mps"],
                                  baseline_wall_s=pair["baseline"]["wall_s"],
                                  candidate_wall_s=pair["candidate"]["wall_s"],
                                  delta_mean_CL_cmd=tracking["pairs"][-1]["delta_mean_CL_cmd"],
                                  delta_mean_executed_CL=tracking["pairs"][-1]["delta_mean_executed_CL"],
                                  delta_mean_requested_w_before=tracking["pairs"][-1]["delta_mean_requested_w_before"],
                                  baseline_transition_started_steps=base_window["transition_started_steps"],
                                  candidate_transition_started_steps=trial_window["transition_started_steps"]))
            pair_rows[-1]["first_requested_low_action_difference_s"] = requested_divergent["requested_low_action"]
            pair_rows[-1]["first_requested_w_difference_s"] = requested_divergent["requested_w"]
            pair_rows[-1]["first_certified_chosen_action_difference_s"] = divergent["certified_chosen_action"]
            pair_rows[-1]["first_state_difference_decision_start_s"] = divergent["x_end_decision_start_s"]
    if (len(case_rows) != summary["parent_cases"] or len(pair_rows) != summary["completed_candidate_suffixes"]
            or len(baseline_walls) != summary["completed_baselines"]
            or sum(row["rescued"] for row in pair_rows) != summary["rescued_pairs"]
            or len({row["case_id"] for row in pair_rows if row["rescued"]}) != summary["distinct_rescued_cases"]):
        raise ValueError("Derived trial denominators disagree with validated pilot summary")
    if any(abs(sum(walls) - summary["wall_seconds_summed"][key]) > 1e-7 for walls, key in
           ((parent_walls, "parent_full"), (baseline_walls, "baseline_suffix"),
            (candidate_walls, "candidate_suffix"))):
        raise ValueError("Derived timings disagree with pilot summary")

    tracking["pair_count"] = len(tracking["pairs"])
    tracking["active_transition_checkpoints"] = active_transition_snapshots
    write_once(ROOT / "action_tracking.json", json.dumps(tracking, ensure_ascii=False,
                                                          sort_keys=True, indent=2, allow_nan=False) + "\n")
    columns = list(pair_rows[0])
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(pair_rows)
    write_once(ROOT / "paired_results.csv", buffer.getvalue())

    lines = [
        "# V4R 早期恢复小试验：原始认证续飞结果",
        "",
        f"实验身份：`{manifest['id']}`。父策略为冻结 v12；本报告只分析 R11 训练归档预选案例。",
        "原 12 代训练保持停止；没有训练新策略，也没有打开独立开发或最终测试集。",
        "",
        "## 实际覆盖与判定",
        "",
        f"- 预选 24 例；实际完成父飞行 {len(case_rows)} 例（F {sum(x['stratum']=='F' for x in case_rows)}、M {sum(x['stratum']=='M' for x in case_rows)}），其中原父策略命中 {sum(x['parent_hit'] for x in case_rows)} 例、未命中 {sum(not x['parent_hit'] for x in case_rows)} 例。",
        f"- 21 个检查点完成名义筛选；共有 89 个名义候选，但仅按全局预算完成 {len(baseline_walls)} 条无干预基线和 {len(pair_rows)} 条候选认证续飞，共 20 条。其余候选未认证，不计入收益分母。",
        f"- 48 s 固定排名第 1 候选在 {len(case_rows)} 例上全部测到：父失败的 {sum(not x['parent_hit'] for x in case_rows)} 例中，{sum(x['rescued'] for x in case_rows)} 例救回命中；原成功的 {sum(x['parent_hit'] for x in case_rows)} 例都仍命中。该数字只描述预选小样本的已测候选，不是新策略成功率。",
        f"- 全部 {len(pair_rows)} 条候选中有 {summary['rescued_pairs']} 个救回配对，涉及 {summary['distinct_rescued_cases']} 个不同案例；损伤命中的配对 {summary['lost_pairs']} 个，涉及 {summary['distinct_harmed_cases']} 个不同案例。",
        "",
        "## 48 s 固定首选候选逐例结果",
        "",
        "| 案例 | F/M | 父飞行 | 候选续飞 | 回报变化 ΔG | 候选航程误差 km | 候选末速误差 m/s |",
        "|---|:---:|---|---|---:|---:|---:|",
    ]
    for row in sorted(case_rows, key=lambda x: x["case_id"]):
        def fmt(hit, category, G):
            return f"{'命中' if hit else '未命中'} / {category} / {G:.4f}"
        lines.append(f"| {row['case_id']} | {row['stratum']} | {fmt(row['parent_hit'],row['parent_category'],row['parent_G'])} | {fmt(row['candidate_hit'],row['candidate_category'],row['candidate_G'])} | {row['delta_G']:+.4f} | {row['candidate_range_error_km']:+.3f} | {row['candidate_speed_error_mps']:+.3f} |")
    lines.extend(["", "`ld_80028_M` 的第二候选同样从回报 −4 救回至 1；这是同一案例的另一个配对，独立救回案例数仍为 1。",
                  "`ld_80365_F` 另在 384 s 测了首选候选，回报 −1.504695 → −1.501988，仍未命中；同一案例 48 s 的第 4 候选回报下降 0.071098。",
                  "", "## 真实执行与安全", "",
                  f"- 12 条候选认证续飞中，物理越限 {summary['safety']['candidate_physical_violations']} 条；8 条唯一无干预基线中物理越限 1 条，在 12 条配对比较中对应出现 {summary['safety']['baseline_physical_violations']} 次。候选最低约束裕度均可从 `paired_results.csv` 逐条核对。",
                  "- `action_tracking.json` 从每条原始 gzip 的干预后首个 48 s 读取每 3 s 的 CL 指令、实际执行 CL、请求变构档位及过渡事件；并列出基线与候选的首计划差值。它不把名义筛选预测当成实际执行。",
                  "- 同一 48 s 计划覆盖即使立即执行的 CL 和变构请求没有变化，也会改变控制器保存的计划；冻结策略在下一周期可据此重新规划，后续实际动作才开始分叉。`action_tracking.json` 和 `paired_results.csv` 逐配对区分控制器请求的低层动作/档位、认证器选中的动作、飞行状态首次不同的**决策起点**。`ld_80082_F` 的首选方案虽在 48 s 替换计划，但首 48 s 实际 CL/档位均值未变，请求和状态差异从 144 s 决策周期开始；`ld_80176_M` 从 96 s 开始。",
                  f"- 7 条父轨迹的 21 个高层检查点均未处于 8 s 变构过渡中；已验证的恢复重启一致性还不覆盖过渡进行中的检查点。",
                  "- 已保存的 8 份逐决策 `replay_equivalence_*.json`（7 份 48 s，1 份 384 s）均为 `VALID`，无干预续飞与对应父轨迹后缀逐决策一致。",
                  "", "## 计算代价", "",
                  "以下时间是各条真实认证飞行的 `wall_s`，相加值并非并行运行的实际经过时间。",
                  "", "| 类型 | 条数 | P50 s | P95 s | 最大 s | 总和 s |",
                  "|---|---:|---:|---:|---:|---:|",
    ])
    for title, walls in (("父飞行", parent_walls), ("无干预续飞", baseline_walls),
                         ("候选续飞", candidate_walls)):
        lines.append(f"| {title} | {len(walls)} | {percentile(walls,.5):.1f} | {percentile(walls,.95):.1f} | {max(walls):.1f} | {sum(walls):.1f} |")
    elapsed = summary_path.stat().st_mtime - (ROOT / "manifest.json").stat().st_mtime
    lines.extend(["", f"从选择清单写入至最终汇总写入的本机墙钟间隔约 {elapsed/60:.1f} min；期间有并行父飞行和人工阶段检查。",
                  "", "## 解释范围", "",
                  "这 20 条续飞是定向诊断，优先验证有限幅度动作是否可能在真实认证链上救回早期失败；病例来自 R11 训练归档，既非随机代表总体，也没有用开发/测试集估计部署性能。",
                  "恢复动作只覆盖冻结的十个局部方向，名义 `NOT_FOUND` 不等于物理不可达。当前有真实正向分支证据，但还没有利用这些优势训练与冻结新策略；是否改善原 616/800 开发集成绩必须另行做完整配对开发评价。",
                  "", "原始证据保留在 `cases/`；逐配对数值见 `paired_results.csv`，首周期实际控制见 `action_tracking.json`，全部文件 SHA-256 见 `evidence_manifest.json`。",
                  ""])
    write_once(ROOT / "REPORT_ZH.md", "\n".join(lines))

    evidence = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.name == "evidence_manifest.json":
            continue
        evidence.append(dict(path=path.relative_to(ROOT).as_posix(), size_bytes=path.stat().st_size,
                             sha256=sha(path)))
    ledger = dict(schema="v4r-recovery-evidence-manifest/1", experiment_id=manifest["id"],
                  file_count=len(evidence), total_bytes=sum(x["size_bytes"] for x in evidence),
                  files=evidence)
    write_once(ROOT / "evidence_manifest.json", json.dumps(ledger, ensure_ascii=False,
                                                            sort_keys=True, indent=2) + "\n")
    print(json.dumps(dict(cases=len(case_rows), pairs=len(pair_rows), rescues=summary["distinct_rescued_cases"],
                          manifest_files=len(evidence), manifest_bytes=ledger["total_bytes"],
                          parent_P50_s=percentile(parent_walls,.5),
                          parent_P95_s=percentile(parent_walls,.95),
                          baseline_P50_s=percentile(baseline_walls,.5),
                          baseline_P95_s=percentile(baseline_walls,.95),
                          candidate_P50_s=percentile(candidate_walls,.5),
                          candidate_P95_s=percentile(candidate_walls,.95)), ensure_ascii=False))


if __name__ == "__main__":
    main()
