"""Render a Chinese evidence report from the frozen cloud_results.py output.

This is an operational presentation layer. It never runs or changes a flight,
fills a missing trajectory, or changes the paired-comparison eligibility rule.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


WINDOWS = ((0, 90), (90, 300), (0, 300), (0, 1200))
GROUPS = ("A", "B", "C", "D", "E")
CONTRASTS = ("B-A", "C-B", "D-C", "D-E")
GROUP_DEFINITION = {
    "A": "固定构型＋常值 CL；物理基线主控制路径，共用学习型安全前视与真实 OCP 备用",
    "B": "固定构型＋常值 CL；双阶段 OCP 代理主控制路径",
    "C": "允许变构＋常值 CL；双阶段 OCP 代理主控制路径",
    "D": "允许变构＋历史 V16 策略迁移；双阶段 OCP 代理主控制路径",
    "E": "固定构型＋同种子历史 V16 策略迁移；双阶段 OCP 代理主控制路径",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{value:.{digits}f}"


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def label(a: int, b: int) -> str:
    return f"{a}–{b} s"


def window(case: dict, a: int, b: int) -> dict | None:
    return next((w for w in case.get("windows", [])
                 if (w.get("start_s"), w.get("end_s")) == (a, b)), None)


def validate(report: dict) -> None:
    if report.get("schema") != "conference-cloud-evidence/1":
        raise ValueError("UNEXPECTED_REPORT_SCHEMA")
    kind = report.get("plan_kind")
    expected = 5 if kind == "pilot" else 357 if kind == "full" else None
    if report.get("expected_cases") != expected:
        raise ValueError("UNEXPECTED_CASE_COUNT")
    cases = report["cases"]
    if len(cases) != expected or len({r["case_id"] for r in cases}) != expected:
        raise ValueError("CASE_LIST_INCOMPLETE_OR_DUPLICATED")
    if report.get("recorded_cases") != sum(c["record_status"] != "NOT_EXECUTED" for c in cases):
        raise ValueError("RECORDED_CASE_COUNT_MISMATCH")
    expected_by_group = {g: 1 for g in GROUPS} if kind == "pilot" else {
        "A": 21, "B": 21, "C": 21, "D": 147, "E": 147}
    actual = Counter(r["group"] for r in cases)
    if dict(actual) != expected_by_group:
        raise ValueError(f"GROUP_COUNTS_MISMATCH: {actual}")
    if report.get("phase_windows_s") != [list(w) for w in WINDOWS]:
        raise ValueError("WINDOWS_CHANGED")
    summaries = {g["group"]: g for g in report["group_summary"]}
    if set(summaries) != set(GROUPS):
        raise ValueError("GROUP_SUMMARY_MISSING")
    for group in GROUPS:
        row = summaries[group]
        if row["expected"] != expected_by_group[group]:
            raise ValueError("GROUP_EXPECTED_MISMATCH")
        if sum(row["statuses"].values()) != row["expected"]:
            raise ValueError("GROUP_STATUS_SUM_MISMATCH")
        if row["statuses"].get("COMPLETED", 0) != sum(
            c["record_status"] == "COMPLETED" for c in cases if c["group"] == group
        ):
            raise ValueError("CASE_GROUP_STATUS_MISMATCH")
    summary = {(r["contrast"], r["start_s"], r["end_s"]): r
               for r in report["contrast_summary"]}
    if len(summary) != len(CONTRASTS) * len(WINDOWS):
        raise ValueError("CONTRAST_SUMMARY_INCOMPLETE")
    pairs = report["pairs"]
    for contrast in CONTRASTS:
        for a, b in WINDOWS:
            row = summary[contrast, a, b]
            subset = [p for p in pairs if (p["contrast"], p["start_s"],
                                            p["end_s"]) == (contrast, a, b)]
            valid = [p for p in subset if p["status"] == "VALID_PAIRED_OBSERVATION"]
            if (row["n_expected"], row["n_valid"]) != (len(subset), len(valid)):
                raise ValueError("PAIR_SUMMARY_COUNT_MISMATCH")
            observed = mean([p["range_difference_km"] for p in valid])
            stated = row["available_pair_mean_km"]
            if (observed is None) != (stated is None) or (
                    observed is not None and abs(observed - stated) > 1e-9):
                raise ValueError("PAIR_SUMMARY_MEAN_MISMATCH")


def render(report: dict, source: Path, driver: dict | None) -> str:
    validate(report)
    kind = report["plan_kind"]
    cases = report["cases"]
    lines = ["# 2091 构型历史最大航程实验：云端实跑结果",
             "", "## 证据范围与实验身份", "",
             f"- 类型：{'五组预检' if kind == 'pilot' else '357 例正式批次'}；"
             f"原任务时长 1200 s；预定观察窗口 0–90、90–300、0–300、0–1200 s。",
             f"- 原始分析文件：`{source.name}`；SHA256 "
             f"`{hashlib.sha256(source.read_bytes()).hexdigest()}`。",
             f"- 预期案例 {report['expected_cases']}，检测到案例 {report['recorded_cases']}；"
             f"全案例共同运行身份：{'已核对' if report['all_case_identity_verified'] else '未全部核对'}。",
             "- 0–300 s 是 1200 s 飞行的前缀分析，未另定义或执行 300 s 独立任务。",
             ""]
    commits = sorted({c.get("source_commit") for c in cases if c.get("source_commit")})
    lines.append("- 实际源码提交：" + (", ".join(f"`{x}`" for x in commits) if commits else "未记录") + "。")
    if driver:
        lines.extend([f"- 调度器：`{driver.get('status', 'UNKNOWN')}`；"
                      f"已完成 {driver.get('completed_cases', '—')}/{driver.get('plan_cases', '—')}；"
                      f"阻断 {driver.get('blocked_cases', '—')}；"
                      f"尚未启动 {driver.get('unstarted_cases', '—')}；"
                      f"本次分配调度耗时 {fmt(driver.get('elapsed_s') / 3600 if driver.get('elapsed_s') is not None else None, 2)} h。"])
    lines += ["", "## 方法与组别", "",
              "所有组共用原 1200 s 动力学、P2 气动、3 s 认证执行、8 s 变构过渡、"
              "30 s 前视、0.1 s 独立审计与真实 OCP 备用。固定组仅允许 F8D_01351；"
              "允许变构组使用既有 2091 气动表。", "",
              "| 组 | 实际方法 |", "|---|---|"]
    lines += [f"| {g} | {GROUP_DEFINITION[g]} |" for g in GROUPS]
    lines += ["", "## 逐组完成及失败", "",
              "| 组 | 完成/预期 | 终止失败 | 工程错误 | 无效记录 | 运行中或中断 | 未执行 | 固定身份 | 实际变构次数 | 完成例全程航程均值/km |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
        subset = [c for c in cases if c["group"] == g]
        tally = Counter(c["record_status"] for c in subset)
        fixed_text = (f"{sum(c['fixed_identity_status'] == 'VERIFIED' for c in subset)}/{len(subset)}"
                      if g in "ABE" else "—")
        transitions = sum(c.get("geometry_changes_recorded") or 0 for c in subset)
        ranges = [c["range_km"] for c in subset if c["record_status"] == "COMPLETED"
                  and c.get("range_km") is not None]
        lines.append(f"| {g} | {tally['COMPLETED']}/{len(subset)} | "
                     f"{tally['TERMINAL_FAILURE']} | {tally['ENGINEERING_ERROR']} | "
                     f"{tally['INVALID_OR_UNREADABLE']} | {tally['RUNNING_OR_INTERRUPTED']} | "
                     f"{tally['NOT_EXECUTED']} | {fixed_text} | {transitions} | "
                     f"{fmt(mean(ranges))}（{len(ranges)}例） |")
    lines += ["", "航程均值只使用已完成完整任务的案例；失败和缺失始终保留在表中分母。"
              "变构次数统计有逐步日志的已记录切换，不代表几何有效性已由原生坐标重新证明。", ""]

    lines += ["## 分阶段实测", "",
              "以下各格为该组有完整记录的案例的阶段航程增量均值（km）及有效案例数；"
              "每格的分母保留该组全部预期案例。D/E 的七个种子共享 21 个场景，不能把 147 例当作 147 个独立场景。", "",
              "| 组 | 0–90 s | 90–300 s | 0–300 s | 0–1200 s |",
              "|---|---:|---:|---:|---:|"]
    for g in GROUPS:
        subset = [c for c in cases if c["group"] == g]
        cells = []
        for a, b in WINDOWS:
            valid = [w["range_increment_km"] for c in subset
                     if (w := window(c, a, b)) is not None
                     and w.get("window_status") == "COMPLETE_RECORDED_TIME"
                     and w.get("range_increment_km") is not None]
            cells.append(f"{fmt(mean(valid))} ({len(valid)}/{len(subset)})")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")

    lines += ["", "## 300 s 时刻的实际状态", "",
              "仅使用原始日志在 300 s 精确记录的步末状态；提前终止的案例不补造终态。"
              "数值为可用案例的简单均值，括号是可用数/预期数。", "",
              "| 组 | 高度/km | 速度/m·s⁻¹ | 航迹角/° | 航程/km | 比能量/MJ·kg⁻¹ | 状态覆盖 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
        subset = [c for c in cases if c["group"] == g]
        states = []
        energies = []
        for c in subset:
            w = window(c, 0, 300)
            if w and w.get("end", {}).get("status") == "STATE_RECORDED":
                x = w["end"].get("state")
                if x is not None and len(x) == 4:
                    states.append(x)
                    energies.append(w.get("specific_energy_end_J_kg"))
        columns = [fmt(mean([x[0] / 1000 for x in states])),
                   fmt(mean([x[1] for x in states]), 2),
                   fmt(mean([math.degrees(x[2]) for x in states]), 3),
                   fmt(mean([x[3] / 1000 for x in states])),
                   fmt(mean([e / 1e6 for e in energies if e is not None]), 3)]
        lines.append(f"| {g} | " + " | ".join(columns) +
                     f" | {len(states)}/{len(subset)} |")

    lines += ["", "## 记录样本中的气动与约束", "",
              "CL、CD、L/D 与累计热载荷取完整窗口内有全部 0.5 s 记录案例的均值；"
              "裕度取这些案例的最小记录值。裕度为正表示记录样本未达到上限。"
              "该表不替代 0.1 s 独立认证 proof，也不代表连续时间全局最小裕度。", "",
              "| 组 | 窗口 | CL | CD | L/D | 热载荷/MJ·m⁻² | 最小动压裕度/kPa | 最小热流裕度/MW·m⁻² | 最小过载裕度/g | 气动记录数/预期 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
        subset = [c for c in cases if c["group"] == g]
        for a, b in ((0, 300), (0, 1200)):
            good = [w for c in subset if (w := window(c, a, b)) is not None
                    and w.get("window_status") == "COMPLETE_RECORDED_TIME"
                    and all(w.get(k) is not None for k in
                            ("CL_sample_mean", "CD_sample_mean", "LD_sample_mean",
                             "sampled_heat_load_MJ_m2"))]
            def minimum_margin(key: str, divisor: float) -> float | None:
                data = [w.get("sampled_constraint_margins", {}).get(key)
                        for w in good]
                vals = [x / divisor for x in data if x is not None]
                return min(vals) if vals else None
            lines.append(f"| {g} | {label(a, b)} | "
                         f"{fmt(mean([w['CL_sample_mean'] for w in good]), 4)} | "
                         f"{fmt(mean([w['CD_sample_mean'] for w in good]), 5)} | "
                         f"{fmt(mean([w['LD_sample_mean'] for w in good]), 3)} | "
                         f"{fmt(mean([w['sampled_heat_load_MJ_m2'] for w in good]), 3)} | "
                         f"{fmt(minimum_margin('q_dyn_Pa', 1000), 2)} | "
                         f"{fmt(minimum_margin('heat_W_m2', 1e6), 3)} | "
                         f"{fmt(minimum_margin('n_g', 1), 3)} | "
                         f"{len(good)}/{len(subset)} |")

    lines += ["", "## 配对模块差值", "",
              "表中正值表示前一个字母组的阶段航程更长。仅使用身份、固定构型状态及阶段记录均通过核对的配对。"
              "95% 区间由原分析器对场景均值重采样给出；覆盖不全时不计算区间，也不将有效配对均值解释为全组效果。", "",
              "| 对比 | 窗口 | 有效/预期 | 有效配对均值/km | 场景重采样95%区间/km | 全覆盖 |",
              "|---|---|---:|---:|---:|---|"]
    contrast_lookup = {(r["contrast"], r["start_s"], r["end_s"]): r
                       for r in report["contrast_summary"]}
    for contrast in CONTRASTS:
        for a, b in WINDOWS:
            row = contrast_lookup[contrast, a, b]
            ci = row.get("scenario_bootstrap_ci95_km")
            ci_str = f"[{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "—"
            lines.append(f"| {contrast} | {label(a, b)} | {row['n_valid']}/{row['n_expected']} | "
                         f"{fmt(row['available_pair_mean_km'])} | {ci_str} | "
                         f"{'是' if row['complete_case_coverage'] else '否'} |")
    lines += ["", "B−A 仅检验主控制路径采用双阶段 OCP 代理的差异，A 仍共用学习型安全前视和真实 OCP 备用；"
              "C−B 检验允许变构的差异；D−C 是允许变构条件下的迁移策略差异；"
              "D−E 是同策略种子下允许变构与固定构型的差异。", ""]

    if kind == "full":
        lines += ["## 七个策略种子逐一列出", "",
                  "每个种子的 D/E 完成数为该种子在 21 个场景的实测完整飞行数；"
                  "配对均值只取有效完整 1200 s 配对，缺失和失败仍计入预期 21。", "",
                  "| 种子 | D 完成/21 | E 完成/21 | D−C 有效/21 | D−C 均值/km | D−E 有效/21 | D−E 均值/km |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        seeds = sorted({c["training_seed"] for c in cases if c["group"] in ("D", "E")})
        if len(seeds) != 7:
            raise ValueError("EXPECTED_SEVEN_SEEDS")
        for seed in seeds:
            d = [c for c in cases if c["group"] == "D" and c["training_seed"] == seed]
            e = [c for c in cases if c["group"] == "E" and c["training_seed"] == seed]
            dc = [p["range_difference_km"] for p in report["pairs"]
                  if p["contrast"] == "D-C" and p["training_seed"] == seed
                  and (p["start_s"], p["end_s"]) == (0, 1200)
                  and p["status"] == "VALID_PAIRED_OBSERVATION"]
            de = [p["range_difference_km"] for p in report["pairs"]
                  if p["contrast"] == "D-E" and p["training_seed"] == seed
                  and (p["start_s"], p["end_s"]) == (0, 1200)
                  and p["status"] == "VALID_PAIRED_OBSERVATION"]
            lines.append(f"| {seed} | {sum(c['record_status'] == 'COMPLETED' for c in d)}/21 | "
                         f"{sum(c['record_status'] == 'COMPLETED' for c in e)}/21 | "
                         f"{len(dc)}/21 | {fmt(mean(dc))} | {len(de)}/21 | {fmt(mean(de))} |")
        lines.append("")

    failed = [c for c in cases if c["record_status"] != "COMPLETED"]
    lines += ["## 全部未完成或无效案例", "",
              f"数量：{len(failed)}/{len(cases)}。各案例的原始身份、状态和阶段数据保存在 `cases.csv`、"
              "`phases.csv` 与原始飞行目录。", ""]
    if failed:
        lines += ["| 案例 | 状态 | 分类 | 原始停止原因 | 已记录时刻/s | 错误 |",
                  "|---|---|---|---|---:|---|"]
        for c in failed:
            err = ((c.get("error_type") or "") + ": " + (c.get("error_message") or "")).strip(": ")
            values = [c["case_id"], c["record_status"], c["completion_category"],
                      c.get("stop") or "—", fmt(c.get("t_end_s"), 0), err or "—"]
            lines.append("| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in values) + " |")
    else:
        lines.append("无。")
    lines += ["", "## 解释边界", "",
              "- 本次 2091 库实跑继承历史 1200 s 最大航程任务。21 个场景来自既有 held-out-3 初态，"
              "曾在历史研究中使用；本次可作配对迁移分析，不称全新独立测试。",
              "- D/E 为可加载的历史 V16 七种子策略迁移。原 2514.036 km 对应的 aligned 重训网络权重缺失，"
              "本报告不宣称复现该数值。五个集成网络也不等于五个独立训练种子。",
              "- 2091 气动表保留已有 P2/过渡模型；控制器最初只用 96 个预筛候选做资格测试。"
              "本批次验证实跑输出，不将原资格结论外推到全库。全库原生坐标和固定前缘证书缺失，"
              "因此不把表内构型切换说成已完成独立几何认证。",
              "- 本实验采用原有压力阻力 P2；不引入摩擦或新的物理模型。"
              "报告的是仿真认证链中的结果，不是实飞性能。",
              "- 任何未完成、认证拒绝、越限、数值失败、工程异常或缺失均保持原样，"
              "不能从部分可用样本推断全组成功率或模块正收益。", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--analysis", type=Path, required=True,
                   help="Frozen cloud_results.py CLOUD_EVIDENCE.json")
    p.add_argument("--out", type=Path, required=True,
                   help="New Markdown file; existing files are never overwritten")
    p.add_argument("--driver-summary", type=Path)
    a = p.parse_args()
    report = load(a.analysis)
    driver = load(a.driver_summary) if a.driver_summary else None
    if driver and (driver.get("schema") != "conference-formal-driver/1" or
                   driver.get("plan_cases") != report.get("expected_cases")):
        raise ValueError("DRIVER_REPORT_IDENTITY_MISMATCH")
    content = render(report, a.analysis, driver)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(content)
        fh.write("\n")
    print(json.dumps({"report": str(a.out), "cases": len(report["cases"]),
                      "failed": sum(c["record_status"] != "COMPLETED" for c in report["cases"])},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
