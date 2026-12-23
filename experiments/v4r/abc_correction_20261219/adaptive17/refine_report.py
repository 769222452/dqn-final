"""Render the two paired Center17 panels without selecting or running a policy."""
from collections import Counter
from math import isfinite

from early17.learning import ACTIONS, SETTINGS
from . import refine_design as design, report

METHODS = dict(student="学生", student_full="学生全程", ars="ARS", ars_full="ARS 全程",
               ars_constant="ARS 固定窗口", adaptive="ARS 自适应")
PANELS = ("admit", "evaluation")
KEYS = ("case_id", "scenario_id", "level", "seed", "target", "target_range_km", "target_speed_mps")
FIELDS = ("start_s", "duration_s", "hit", "G", "failed", "physical_violation", "failure_category",
          "reason", "t_end", "dD_km", "dV_mps")
INTERRUPTIONS = {"CERTIFICATION_REJECTED", "EXECUTION_REJECTED", "AERODYNAMIC_MODEL_DOMAIN_EXIT",
                 "PHYSICAL_CONSTRAINT_VIOLATION"}
FOCUS = (("ars", "student"), ("ars_full", "student_full"), ("adaptive", "student_full"),
         ("adaptive", "ars"), ("adaptive", "ars_full"), ("adaptive", "ars_constant"))


def _window(name):
    return (None, None) if name == "base" else tuple(ACTIONS[name])


def _validate(panels, selection, decision):
    """The worker already audits trajectories. Check panel membership and alignment here."""
    check = report._check
    check(set(panels) == set(PANELS) and tuple(METHODS) == design.METHODS, "expected both center panels")
    constant, chosen = selection["constant"], selection["chosen"]
    check(constant == "base" or constant in ACTIONS, "unknown fixed window")
    check(chosen is None or type(chosen) is int and 0 <= chosen < len(SETTINGS), "unknown timing rule")
    check(decision["selected"] in ("student_full", "adaptive") and isinstance(decision["reasons"], list)
          and all(isinstance(r, str) for r in decision["reasons"]), "invalid frozen decision")
    windows = dict(student="base", student_full=design.ALWAYS, ars="base", ars_full=design.ALWAYS, ars_constant=constant)
    allowed = {m: {_window(name)} for m, name in windows.items()}
    allowed["adaptive"] = {_window("base")}
    if chosen is not None:
        allowed["adaptive"].update(map(tuple, ACTIONS.values()))
    cohorts = design.cohorts()
    cases = []
    for split in PANELS:
        rows = panels[split]
        check(set(rows) == set(METHODS) and all(len(a) == design.COUNTS[split] for a in rows.values()),
              f"{split} method or denominator mismatch")
        expected = {p["case"]["scenario"]["seed"]: p for p in cohorts[split]}
        for i, ref in enumerate(rows["student_full"]):
            seed = ref["seed"]
            check(type(seed) is int and seed in expected, f"{split} invalid or repeated task")
            point = expected.pop(seed)
            case = point["case"]
            key, target = case["case_id"], case["target"]
            tags = (key, case["scenario_id"], "L2", seed, target["name"], target["range_km"], target["speed_mps"])
            for method in METHODS:
                row = rows[method][i]
                check(tuple(row[k] for k in KEYS) == tags, f"unpaired {split} {method} {key}")
                check((row["start_s"], row["duration_s"]) in allowed[method], f"wrong window for {method}")
                category = row["failure_category"]
                check(all(type(row[k]) is bool for k in ("hit", "failed", "physical_violation"))
                      and all(type(row[k]) in (int, float) and isfinite(row[k]) for k in ("G", "dD_km", "dV_mps", "t_end"))
                      and -4 <= row["G"] <= 1 and row["failed"] == (row["reason"] != "END")
                      and (category in INTERRUPTIONS if row["failed"] else
                           category == ("COMPLETED_HIT" if row["hit"] else "COMPLETED_MISS"))
                      and row["hit"] == (not row["failed"] and abs(row["dD_km"]) <= 5
                                        and abs(row["dV_mps"]) <= 25)
                      and row["physical_violation"] == (category == "PHYSICAL_CONSTRAINT_VIOLATION"),
                      f"invalid outcome {split} {method} {key}")
                cases.append(dict(panel=split, method=method, cell=point["cell"],
                                  **{k: row[k] for k in KEYS + FIELDS}))
        check(not expected, f"incomplete {split} panel")
    return cases


def _timing(rows):
    counts = Counter((r["start_s"], r["duration_s"]) for r in rows)
    inactive = counts.pop((None, None), 0)
    windows = "、".join(f"{t:g}/{d:g}（{n} 例）" for (t, d), n in sorted(counts.items()))
    return f"自适应策略有 {inactive}/{len(rows)} 例未启用正则。" + (
        f"其余按计划启动秒数/持续秒数分组为 {windows}。" if windows else "")


def _markdown(panels, selection, decision, results, pairs):
    selected, constant = decision["selected"], selection["constant"]
    frozen = results["evaluation", selected]
    reasons = "、".join(map(report._text, decision["reasons"]))
    gate = f"采纳集未通过的检查为 {reasons}。" if reasons else "自适应方案通过采纳检查。"
    contrast = pairs["evaluation", "adaptive", "student_full"]
    fixed = "不启用" if constant == "base" else "从 {} s 开始，持续 {} s".format(*ACTIONS[constant])
    rule = ("自适应选时无合格方案，沿用无干预 ARS。" if selection["chosen"] is None else
            f'自适应方案采用配置 {selection["chosen"]}，根据飞行状态选择启动时刻和时长，也可全程不启用。')
    lines = [
        "# 中心区 DAgger 学生的 ARS 优化与自适应选形", "",
        f'按采纳集冻结的策略为 **{METHODS[selected]}**。独立评价命中 **{frozen["hits"]}/{frozen["n"]}**'
        f'（{frozen["hit_rate"]:.2%}），平均 G 为 {frozen["mean_G"]:.4f}。{gate}', "",
        f'独立评价中，自适应方案相对学生全程方案挽回 {contrast["gained"]} 例，丢失 {contrast["lost"]} 例，'
        f'命中率差为 {100*contrast["hit_rate_delta"]:+.2f} 个百分点，平均 G 差为 {contrast["mean_G_delta"]:+.4f}。', "",
        "学生为本轮冻结的 DAgger 网络，ARS 在此基础上优化修正网络的六个输出偏置。"
        "表中单列的学生和 ARS 均关闭零档参考阻力正则。"
        "全程方案在 1200 s 内始终对零档使用 0.25 的权重。"
        f"训练侧选出的固定方案为 {constant}（{fixed}）。{rule}"
        "两个窗口方案在启用期间也只对零档使用 0.25 的权重。", "",
        "目标航程为 [2225, 2275) km，末速为 [1400, 1500) m/s，按 2250 km 和 1450 m/s 等分为四格。"
        "六种方法逐例共用目标和 L2 扰动。完成飞行且航程和末速绝对误差分别不超过 5 km 和 25 m/s 才计命中。"
        "命中率和平均 G 包含全部中断。两项平均绝对误差只统计完成飞行，空值表示无完成样本。", "",
    ]
    for split, title in (("evaluation", "独立评价"), ("admit", "采纳集")):
        n = design.COUNTS[split] // 4
        lines += [f"## {title}（每格 {n} 例，共 {4*n} 例）", "",
                  "|方法|命中/总数|命中率及 95% 区间|平均 G|完成|航程误差 (km)|末速误差 (m/s)|中断|物理越限|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m, name in METHODS.items():
            r = results[split, m]
            lines.append(f'|{name}|{r["hits"]}/{r["n"]}|{report._ci(r)}|{r["mean_G"]:.4f}|{r["completed"]}|'
                         f'{report._num(r["mae_range_km"])}|{report._num(r["mae_speed_mps"])}|'
                         f'{r["failed"]}|{r["physical"]}|')
        lines += ["", _timing(panels[split]["adaptive"]), "",
                  "|方法相对基准|挽回|丢失|命中率差及 95% 区间（百分点）|平均 G 差及 95% 区间|新增中断|新增越限|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for m, b in FOCUS:
            p = pairs[split, m, b]
            lines.append(f'|{METHODS[m]} 相对 {METHODS[b]}|{p["gained"]}|{p["lost"]}|'
                         f'{100*p["hit_rate_delta"]:+.2f} [{100*p["hit_low95"]:+.2f}, {100*p["hit_high95"]:+.2f}]|'
                         f'{p["mean_G_delta"]:+.4f} [{p["G_low95"]:+.4f}, {p["G_high95"]:+.4f}]|'
                         f'{p["new_failed"]}|{p["new_physical"]}|')
        lines.append("")
    lines += [
        "挽回指仅前者命中，丢失指仅基准命中。差值均为前者减基准。"
        "新增中断和越限只计基准未发生该事件的配对。物理越限已计入中断。", "",
        "假设各格内任务独立抽样，逐项采用双侧 95% Hoeffding 区间。命中率、配对命中差、配对 G 差的取值跨度依次为 1、2、10。"
        "未作多重比较校正。采纳集只比较自适应方案和学生全程方案的采纳资格，独立评价不参与选择。"
        "仅用训练种子 17，区间不含重新训练的变异。未运行正式测试集，历史命中率不能外推到本轮学生。", "",
        "[汇总与中断分类](results.csv) · [配对差值](paired.csv) · [逐例记录](cases.csv)", ""]
    return "\n".join(lines).encode("utf8")


def render(panels, selection, decision) -> dict[str, bytes]:
    """Create deterministic report bytes from a frozen decision and paired rows."""
    try:
        cases = _validate(panels, selection, decision)
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"invalid refinement inputs: {exc}") from exc
    results, pairs = {}, {}
    for split in PANELS:
        rows = panels[split]
        for m in METHODS:
            results[split, m] = dict(panel=split, method=m, selected=m == decision["selected"],
                                     **report._metrics(rows[m]))
            for b in METHODS:
                if m != b and (b in ("student_full", "ars") or m == "adaptive" or (m, b) in FOCUS):
                    pairs[split, m, b] = dict(panel=split, method=m, reference=b, **report._paired(rows[m], rows[b]))
    return {"report_zh.md": _markdown(panels, selection, decision, results, pairs),
            "results.csv": report._csv(list(results.values())), "paired.csv": report._csv(list(pairs.values())),
            "cases.csv": report._csv(cases)}
