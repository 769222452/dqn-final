"""Read-only analysis of frozen policies; never launches or selects a flight.

All declared methods and cases remain in the output, including missing records.
Paired intervals resample whole test scenarios, not time samples or networks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = (17, 23, 41, 59, 83, 97, 101)
MODES = ("fixed", "morph")
METRICS = ("range_km", "G", "completed")
BOOTSTRAP_SEED = 0


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def method_id(mode, seed):
    return mode + ("_constant" if seed is None else "_s%d" % seed)


def methods():
    return [(mode, seed) for mode in MODES for seed in (None, *SEEDS)]


def finite(value):
    return bool(isinstance(value, (int, float, bool)) and np.isfinite(value))


def _mean(values):
    numbers = [float(x) for x in values if finite(x)]
    return float(np.mean(numbers)) if numbers else None


def scenarios_from(path):
    data = load(path)
    scenarios = [data["nominal"], *data["test"]]
    if len(data["test"]) != 40 or len({x["scenario_id"] for x in scenarios}) != 41:
        raise ValueError("Expected exactly 40 unique test scenarios and a separate nominal scenario")
    offsets = [(float(x["offset_h_m"]), float(x["offset_V_mps"])) for x in scenarios]
    if offsets[0] != (0., 0.) or len(set(offsets)) != 41:
        raise ValueError("Duplicate or nominal-overlapping initial states")
    return scenarios


def case_matrix(out, scenarios):
    """Prefer the completed manifest, otherwise preserve partial per-case evidence."""
    out = Path(out)
    source = out / "GENERALIZATION.json"
    if source.exists():
        manifest = load(source)
        if manifest.get("selection_used_test_results") is not False:
            raise ValueError("Frozen evaluation does not attest test independence")
        cases = manifest["cases"]
        if manifest["expected"] != 656 or manifest["recorded"] != len(cases):
            raise ValueError("Generalization manifest counts disagree")
    else:
        cases = [load(p) for p in sorted((out / "evaluation").glob("*/*/summary.json"))]
    expected_scenarios = {x["scenario_id"]: x for x in scenarios}
    indexed = {}
    for case in cases:
        key = (case["mode"], case["seed"], case["scenario"]["scenario_id"])
        if key[:2] not in methods() or key[2] not in expected_scenarios:
            raise ValueError("Unknown evaluation identity: %s" % (key,))
        if case["scenario"] != expected_scenarios[key[2]]:
            raise ValueError("Scenario identity differs: " + key[2])
        if case["method"] != ("constant" if key[1] is None else "learned"):
            raise ValueError("Method/seed identity differs")
        if key in indexed:
            raise ValueError("Duplicate evaluation case: %s" % (key,))
        if case["completed"] and (case["stop"] != "DONE" or case["terminal_outcome"] != "SUCCESS"
                                 or abs(case["t_end_s"] - 300.) > 1e-6):
            raise ValueError("Invalid completion claim: %s" % (key,))
        if key[0] == "fixed" and not case.get("fixed_geometry_verified", False):
            raise ValueError("Fixed geometry was not verified: %s" % (key,))
        indexed[key] = case
    rows = []
    for mode, seed in methods():
        for scenario in scenarios:
            sid = scenario["scenario_id"]
            case = indexed.get((mode, seed, sid))
            error = out / "evaluation" / method_id(mode, seed) / sid / "error.json"
            row = {"method_id": method_id(mode, seed), "mode": mode, "seed": seed,
                   "scenario_id": sid, "split": "nominal" if scenario == scenarios[0] else "test",
                   "offset_h_m": scenario["offset_h_m"], "offset_V_mps": scenario["offset_V_mps"],
                   "record_status": "RECORDED" if case else ("ENGINEERING_ERROR" if error.exists() else "MISSING"),
                   "category": case["category"] if case else ("ENGINEERING_ERROR" if error.exists() else "MISSING")}
            for name in (*METRICS, "t_end_s", "stop", "terminal_outcome", "geometry_changes", "wall_s",
                         "fixed_geometry_verified", "physical_violation_records"):
                value = case.get(name) if case else None
                row[name] = None if isinstance(value, float) and not np.isfinite(value) else value
            row["error_path"] = str(error.relative_to(out)) if error.exists() else None
            rows.append(row)
    return rows


def method_summary(rows):
    result = []
    for mode, seed in methods():
        name = method_id(mode, seed)
        for split in ("test", "nominal"):
            group = [x for x in rows if x["method_id"] == name and x["split"] == split]
            recorded = [x for x in group if x["record_status"] == "RECORDED"]
            result.append({"method_id": name, "mode": mode, "seed": seed, "split": split,
                "expected": len(group), "recorded": len(recorded),
                "missing": sum(x["record_status"] == "MISSING" for x in group),
                "engineering_errors": sum(x["record_status"] == "ENGINEERING_ERROR" for x in group),
                "completed": sum(bool(x["completed"]) for x in recorded),
                "completion_rate_recorded": _mean([x["completed"] for x in recorded]),
                "failed_recorded": sum(not x["completed"] for x in recorded),
                "range_mean_km": _mean([x["range_km"] for x in recorded]),
                "return_mean": _mean([x["G"] for x in recorded]),
                "range_observed": sum(finite(x["range_km"]) for x in recorded),
                "geometry_changes_mean": _mean([x["geometry_changes"] for x in recorded]),
                "recorded_case_wall_s_sum": sum(x["wall_s"] for x in recorded if finite(x["wall_s"])),
                "categories": dict(Counter(x["category"] for x in group))})
    return result


def bootstrap_mean(values, n_resamples=10000, seed=BOOTSTRAP_SEED):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None, None, None
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite paired difference")
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), (n_resamples, len(values)))].mean(axis=1)
    low, high = np.quantile(samples, [.025, .975])
    return float(values.mean()), float(low), float(high)


def paired_statistics(rows, n_resamples=10000):
    pairs = [(method_id(mode, seed), method_id(mode, None), "learned_minus_constant")
             for mode in MODES for seed in SEEDS]
    pairs += [(method_id("morph", seed), method_id("fixed", seed), "morph_minus_fixed") for seed in SEEDS]
    pairs += [("morph_constant", "fixed_constant", "constant_morph_minus_fixed")]
    indexed = {(x["method_id"], x["scenario_id"]): x for x in rows if x["split"] == "test"}
    ids = sorted({x["scenario_id"] for x in rows if x["split"] == "test"})
    result = []
    differences = []
    for a, b, comparison in pairs:
        summary = {"comparison": comparison, "method_a": a, "method_b": b, "expected_pairs": len(ids)}
        count = 0
        for sid in ids:
            ra, rb = indexed.get((a, sid)), indexed.get((b, sid))
            recorded = ra and rb and ra["record_status"] == rb["record_status"] == "RECORDED"
            count += bool(recorded)
            row = {"comparison": comparison, "method_a": a, "method_b": b, "scenario_id": sid,
                   "both_recorded": bool(recorded)}
            for metric in METRICS:
                row[metric + "_difference"] = (float(ra[metric]) - float(rb[metric])
                    if recorded and finite(ra[metric]) and finite(rb[metric]) else None)
            differences.append(row)
        summary["recorded_pairs"] = count
        summary["coverage_complete"] = count == len(ids) == 40
        relevant = differences[-len(ids):]
        for metric in METRICS:
            values = [r[metric + "_difference"] for r in relevant if finite(r[metric + "_difference"])]
            mean, lo, hi = bootstrap_mean(values, n_resamples)
            summary.update({metric + "_pairs": len(values), metric + "_mean_difference": mean,
                            metric + "_ci95_low": lo, metric + "_ci95_high": hi})
        result.append(summary)
    return result, differences


def training_rows(out):
    summary, history = [], []
    for mode in MODES:
        for seed in SEEDS:
            path = Path(out) / "train" / method_id(mode, seed)
            state_file, receipt_file = path / "state.json", path / "TRAIN_COMPLETE.json"
            state = load(state_file) if state_file.exists() else {}
            receipt = load(receipt_file) if receipt_file.exists() else {}
            if receipt and receipt.get("state_sha256") != sha(state_file):
                raise ValueError("Training receipt/checkpoint hash mismatch: " + str(path))
            records = state.get("history", [])
            for k, record in enumerate(records):
                after = records[k + 1]["G_before"] if k + 1 < len(records) else state.get("G")
                row = {"method_id": method_id(mode, seed), "mode": mode, "seed": seed,
                       "iteration_index": record["iteration"], "accepted": record["accepted"],
                       "G_before": record["G_before"], "G_after": after,
                       "labels": record.get("labels"), "invalid_labels": record.get("invalid"),
                       "positive_pairs": record.get("positive_pairs")}
                for key in ("branch", "fit", "candidates", "total"):
                    row["wall_" + key + "_s"] = record.get("wall_s", {}).get(key)
                history.append(row)
            summary.append({"method_id": method_id(mode, seed), "mode": mode, "seed": seed,
                "status": "COMPLETE" if receipt else ("PARTIAL" if state else "MISSING"),
                "iterations": state.get("iteration"), "accepted_iterations": sum(bool(r["accepted"]) for r in records),
                "final_G": state.get("G"), "stop_reason": receipt.get("reason", state.get("converged", {}).get("reason")),
                "recorded_iteration_wall_s_sum": sum(r.get("wall_s", {}).get("total", 0.) for r in records),
                "last_invocation_wall_s": receipt.get("invocation_wall_s"),
                "preserved_attempts": len(list((path / "attempts").glob("*"))),
                "engineering_error_records": len(list(path.glob("error_*.json")))})
    return summary, history


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()} for row in rows)


def figures(folder, summaries, pairs, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei")
    font = next((f for f in candidates if f in available), None)
    plt.rcParams.update({"font.family": font or "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "savefig.dpi": 300})
    # English fallback avoids unreadable missing-glyph boxes on minimal cloud images.
    labels = {"gain": "相对同模式常值策略的航程差 / km" if font else "Range difference vs same-mode constant / km",
              "seed": "训练种子" if font else "Training seed", "fixed": "固定构型" if font else "Fixed geometry",
              "morph": "允许变构" if font else "Morphing", "rate": "完整飞行比例" if font else "Completed fraction",
              "iteration": "迭代轮数" if font else "Iteration", "return": "名义训练回报" if font else "Nominal training return"}
    colors = {"fixed": "#1C5488", "morph": "#16898D"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
    for ax, mode in zip(axes, MODES):
        for k, seed in enumerate(SEEDS):
            row = next(x for x in pairs if x["method_a"] == method_id(mode, seed) and x["comparison"] == "learned_minus_constant")
            mean = row["range_km_mean_difference"]
            if mean is not None:
                ax.errorbar(k, mean, yerr=[[mean-row["range_km_ci95_low"]], [row["range_km_ci95_high"]-mean]],
                            fmt="o", color=colors[mode], capsize=3, mfc=colors[mode] if row["coverage_complete"] else "white")
        ax.axhline(0, color="#777777", lw=.8)
        ax.set(xticks=range(len(SEEDS)), xticklabels=SEEDS, xlabel=labels["seed"], title=labels[mode])
        ax.grid(axis="y", color="#E4E8ED", lw=.6)
    axes[0].set_ylabel(labels["gain"])
    save_figure(fig, folder, "seed_range_difference")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
    for ax, mode in zip(axes, MODES):
        group = [x for x in summaries if x["split"] == "test" and x["mode"] == mode]
        values = [x["completion_rate_recorded"] if x["completion_rate_recorded"] is not None else np.nan for x in group]
        bars = ax.bar(range(8), values, color=colors[mode], width=.65)
        for bar, row in zip(bars, group):
            if row["recorded"] != row["expected"]:
                bar.set_hatch("//")
        ax.set(xticks=range(8), xticklabels=["常值" if font else "Const", *SEEDS], ylim=(0, 1.05), title=labels[mode], xlabel=labels["seed"])
        ax.grid(axis="y", color="#E4E8ED", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(labels["rate"])
    save_figure(fig, folder, "completion_by_seed")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
    for ax, mode in zip(axes, MODES):
        for seed in SEEDS:
            group = [x for x in history if x["mode"] == mode and x["seed"] == seed]
            if group:
                x = [group[0]["iteration_index"], *[r["iteration_index"]+1 for r in group]]
                y = [group[0]["G_before"], *[r["G_after"] for r in group]]
                ax.plot(x, y, lw=1.2, label=str(seed))
        ax.set(xlabel=labels["iteration"], title=labels[mode]); ax.grid(color="#E4E8ED", lw=.6)
        if ax.lines:
            ax.legend(ncol=2, frameon=False, fontsize=8)
    axes[0].set_ylabel(labels["return"])
    save_figure(fig, folder, "training_curves")
    return {"font": font or "DejaVu Sans", "language": "zh" if font else "en_minimal_image_fallback"}


def save_figure(fig, folder, name):
    import matplotlib.pyplot as plt
    for suffix in ("png", "pdf"):
        fig.savefig(Path(folder) / (name + "." + suffix), bbox_inches="tight")
    plt.close(fig)


def fmt(value, digits=3):
    return "缺失" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def markdown_report(summary):
    test = [x for x in summary["methods"] if x["split"] == "test"]
    nominal = [x for x in summary["methods"] if x["split"] == "nominal"]
    lines = ["# 2089 构型完整重训与冻结泛化评价", "",
        f"记录状态：**{summary['status']}**；完整矩阵 656 条，已记录 {summary['recorded']} 条，完成 300 s 飞行 {summary['completed']} 条。", "",
        "本报告评估独立 300 s 最大航程任务。14 个独立种子/构型权限策略与 2 个常值基线全部列出；五个集成网络不作为五个独立训练种子。",
        "40 个未见高度/速度初态单独统计，名义初态不混入泛化均值与置信区间。泛化结论限于所列初态范围。", "",
        "## 冻结策略的 40 个未见初态结果", "",
        "| 策略 | 已记录/应有 | 完整飞行/已记录 | 失败 | 缺失/工程错误 | 平均航程 km | 平均回报 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in test:
        lines.append(f"| {r['method_id']} | {r['recorded']}/{r['expected']} | {r['completed']}/{r['recorded']} | {r['failed_recorded']} | {r['missing']}/{r['engineering_errors']} | {fmt(r['range_mean_km'])} | {fmt(r['return_mean'], 6)} |")
    lines += ["", "均值保留提前终止与失败飞行的实际记录，不进行成功样本筛选。缺失或工程错误没有伪造终点；覆盖不足时均值仅描述已记录样本。", "",
        "## 场景配对差值", "", "差值方向为前者减后者。95% 区间使用固定种子的 10000 次场景有放回重采样；每次整行配对采样，名义初态不参与。", "",
        "| 前者 − 后者 | 配对覆盖 | 航程差 km [95% CI] | 回报差 [95% CI] | 完成率差 [95% CI] |",
        "|---|---:|---:|---:|---:|"]
    for r in summary["pairs"]:
        text = []
        for metric, digits in (("range_km", 3), ("G", 6), ("completed", 3)):
            text.append(f"{fmt(r[metric+'_mean_difference'],digits)} [{fmt(r[metric+'_ci95_low'],digits)}, {fmt(r[metric+'_ci95_high'],digits)}]")
        lines.append(f"| {r['method_a']} − {r['method_b']} | {r['recorded_pairs']}/40 | " + " | ".join(text) + " |")
    lines += ["", "覆盖不足的区间仅适用于已观测配对，不能作为完整 40 场景的效应估计。各指标的有效配对数记录在 paired_statistics.csv；区间未作多重比较校正，不据此择优挑选种子。", "",
        "## 名义初态（独立列示）", "", "| 策略 | 状态/类别 | 航程 km | 回报 |", "|---|---|---:|---:|"]
    for r in nominal:
        lines.append(f"| {r['method_id']} | {json.dumps(r['categories'],ensure_ascii=False)} | {fmt(r['range_mean_km'])} | {fmt(r['return_mean'],6)} |")
    lines += ["", "## 训练覆盖与停止规则", "", "| 策略 | 状态 | 迭代轮数 | 采纳轮数 | 停止原因 | 已记录迭代小时 | 保存的中断尝试 |", "|---|---|---:|---:|---|---:|---:|"]
    for r in summary["training"]:
        lines.append(f"| {r['method_id']} | {r['status']} | {fmt(r['iterations'])} | {r['accepted_iterations']} | {r['stop_reason'] or '未完成/缺失'} | {r['recorded_iteration_wall_s_sum']/3600:.3f} | {r['preserved_attempts']} |")
    lines += ["", "训练时间为各 state.json 的 history.wall_s.total 之和，不含没有形成迭代记录的中断耗时，且并行训练的时间不能相加当作实验墙钟。TRAIN_COMPLETE 的 invocation_wall_s 仅为最后一次调用。作业总墙钟以流水线和调度日志为准。", "",
        "## 失败与数据完整性", "", "类别计数包含全部预期格；详细错误路径、逐场景结果及配对差值分别见 cases.csv 与 paired_cases.csv。", "",
        "```json", json.dumps(summary["categories"], ensure_ascii=False, indent=2), "```", "",
        "两组从母构型 G42（运行编号 ladder_00000）起飞。固定构型必须由逐步记录确认 G42 不变；completed 只接受 DONE、SUCCESS 且 t=300 s 同时满足。保留认证拒绝、执行拒绝、物理越限、模型域退出、数值错误等原始类别。该对照衡量相对母构型固定设计的收益，不称为相对全任务最优固定构型的收益。", "",
        "## 图表与可追溯文件", "", "- seed_range_difference.png / .pdf：每个种子相对同模式常值基线的航程差；空心点表示覆盖不全。",
        "- completion_by_seed.png / .pdf：全部策略完成率；斜线柱表示覆盖不全。",
        "- training_curves.png / .pdf：全部种子的已接受策略训练回报。",
        "- cases.csv、method_summary.csv、paired_cases.csv、paired_statistics.csv、training_summary.csv、training_history.csv。",
        "- REPORT_SUMMARY.json 与 REPORT_INPUTS.json：机器可读汇总与输入文件 SHA256。", "",
        "所有图由上述原始记录生成。没有重新训练、重新飞行或根据泛化结果修改策略。"]
    return "\n".join(lines) + "\n"


def generate(out, scenarios_path, protocol_path=None, report_dir=None, make_plots=True):
    out = Path(out)
    destination = Path(report_dir) if report_dir else out / "report"
    destination.mkdir(parents=True, exist_ok=True)
    rows = case_matrix(out, scenarios_from(scenarios_path))
    summaries = method_summary(rows)
    pairs, differences = paired_statistics(rows)
    training, history = training_rows(out)
    all_complete = all(r["record_status"] == "RECORDED" for r in rows) and all(r["status"] == "COMPLETE" for r in training)
    summary = {"schema": "conference-retrain-report/1", "status": "COMPLETE" if all_complete else "PARTIAL",
               "expected": len(rows), "recorded": sum(r["record_status"] == "RECORDED" for r in rows),
               "completed": sum(bool(r["completed"]) for r in rows),
               "categories": dict(Counter(r["category"] for r in rows)), "methods": summaries,
               "pairs": pairs, "training": training,
               "bootstrap": {"unit": "paired_test_scenario", "resamples": 10000, "seed": BOOTSTRAP_SEED,
                             "confidence": .95, "nominal_excluded": True, "multiplicity_adjusted": False}}
    for name, data in (("cases", rows), ("method_summary", summaries), ("paired_cases", differences),
                       ("paired_statistics", pairs), ("training_summary", training), ("training_history", history)):
        write_csv(destination / (name + ".csv"), data)
    if make_plots:
        summary["figures"] = figures(destination, summaries, pairs, history)
    inputs = [Path(scenarios_path)] + ([Path(protocol_path)] if protocol_path else [])
    for name in ("GENERALIZATION.json", "FROZEN.json", "PIPELINE.json"):
        if (out / name).exists():
            inputs.append(out / name)
    inputs += sorted((out / "train").glob("*/state.json")) + sorted((out / "train").glob("*/TRAIN_COMPLETE.json"))
    inputs += sorted((out / "evaluation").glob("*/*/summary.json")) + sorted((out / "evaluation").glob("*/*/error.json"))
    write_json(destination / "REPORT_INPUTS.json", [{"path": str(p), "sha256": sha(p)} for p in inputs])
    write_json(destination / "REPORT_SUMMARY.json", summary)
    (destination / "REPORT_ZH.md").write_text(markdown_report(summary), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    result = generate(args.out, args.scenarios, args.protocol, args.report_dir)
    print(json.dumps({"status": result["status"], "recorded": result["recorded"], "expected": result["expected"]}))


if __name__ == "__main__":
    main()
