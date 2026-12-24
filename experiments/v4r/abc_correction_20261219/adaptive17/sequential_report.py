"""Validate and summarize the Center17 sequential collector experiment. No selection."""
from itertools import combinations
from math import isfinite
import re

from . import contract as t, evidence, report, sequential_design as design, space
from .report import _check as check


ROLES = {"heads": ("bc", "plan_only", "correction_only", "old12"),
         "evaluation": ("bc", "champion", "latest", "balanced")}
LABEL = dict(bc="初始 BC", old12="旧版第 12 轮候选", plan_only="仅换初始计划头",
             correction_only="仅换后续修正头", champion="采纳策略",
             latest="连续训练第 12 轮", balanced="末轮平衡权重")
FIELDS = ("case_id", "scenario_id", "level", "seed", "target", "target_range_km", "target_speed_mps",
          "hit", "G", "failed", "physical_violation", "failure_category", "reason", "t_end",
          "range_km", "V_end", "dD_km", "dV_mps", "n_switches", "min_margin", "wall_s")


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _summary(m, n):
    check(m["n"] == n and all(type(m[k]) is int for k in ("n", "hits", "failed", "physical"))
          and 0 <= m["physical"] <= m["failed"] <= m["n"] and 0 <= m["hits"] <= n - m["failed"]
          and type(m["mean_G"]) in (float, int) and isfinite(m["mean_G"]) and -4 <= m["mean_G"] <= 1,
          "invalid generation metrics")


def _generations(history, models):
    check(len(history) == 12, "expected 12 generations")
    collector = champion = models["bc"]
    rows = []
    for i, entry in enumerate(history, 1):
        gate = entry["gate"]
        candidate, accepted = entry["candidate"], gate["accepted"]
        why = gate["reasons"]
        check(type(entry["generation"]) is int and entry["generation"] == i and _sha(candidate)
              and entry["collector"] == collector and entry["champion_before"] == champion
              and type(accepted) is bool and isinstance(why, list) and all(isinstance(r, str) for r in why)
              and accepted == (not why), f"invalid lineage or gate at generation {i}")
        after = candidate if accepted else champion
        check(entry["champion_after"] == after, f"invalid champion at generation {i}")
        parent, trial = gate["parent_metrics"], gate["candidate_metrics"]
        for m in (parent, trial):
            _summary(m, 192)
        rescued, lost = gate["rescued"], gate["lost"]
        check(type(rescued) is int and type(lost) is int and 0 <= rescued <= 192-parent["hits"]
              and 0 <= lost <= parent["hits"] and rescued-lost == trial["hits"]-parent["hits"],
              "inconsistent paired gate counts")
        train = entry["collector_metrics"]
        if train is not None:
            check(train["n"] in (160, 192), "incorrect collection denominator")
            _summary(train, train["n"])
        row = dict(generation=i, collector=collector, candidate=candidate, champion_before=champion,
                   champion_after=after, accepted=accepted, reasons="|".join(why),
                   rescued=rescued, lost=lost, mean_G_delta=trial["mean_G"]-parent["mean_G"])
        for name, metric in (("collector", train), ("parent", parent), ("candidate", trial)):
            for key in ("n", "hits", "mean_G", "failed", "physical"):
                row[f"{name}_{key}"] = metric[key] if metric is not None else None
        rows.append(row)
        collector, champion = candidate, after
    check((collector, champion) == (models["latest"], models["champion"]), "wrong final policy")
    return rows


def _align(panels, frozen):
    """Bind each outcome to the frozen point, then reorder independently of worker finish time."""
    check(space.CENTER_ONLY and set(panels) == set(ROLES) == set(frozen["panel_sha"]), "wrong panels")
    limits = evidence.audit.validate_paired_config(t.c.CFG)
    expected = design.new_panels(set())
    cases, aligned = [], {}
    for split, roles in ROLES.items():
        points, rows = panels[split]["points"], panels[split]["rows"]
        n = design.PANELS[split][1]
        check(len(points) == n and set(rows) == set(roles)
              and t.digest(points) == frozen["panel_sha"][split] == t.digest(expected[split]),
              f"changed {split} panel")
        for role in roles:
            source = rows[role]
            index = {row["case_id"]: row for row in source}
            check(len(index) == len(source) == n, f"incorrect denominator for {split} {role}")
            ordered = []
            for point in points:
                case = point["case"]
                row = index[case["case_id"]]
                check(row["scenario_id"] == case["scenario_id"], "unpaired scenario")
                evidence._row(row, case, role, frozen, limits)
                ordered.append(row)
                cases.append(dict(panel=split, role=role, cell=point["cell"], policy_sha256=frozen["models"][role],
                                  **{k: row[k] for k in FIELDS}))
            aligned[split, role] = ordered
    return cases, aligned


def _tables(panels, aligned, models):
    results, pairs = [], []
    for split, roles in ROLES.items():
        cells = [p["cell"] for p in panels[split]["points"]]
        for cell in ("all", *sorted(set(cells))):
            grouped = {}
            for role in roles:
                subset = [r for r, k in zip(aligned[split, role], cells, strict=True) if cell in ("all", k)]
                grouped[role] = subset
                results.append(dict(panel=split, cell=cell, role=role, policy_sha256=models[role],
                                    **report._metrics(subset, cell=cell != "all")))
            for right, left in combinations(roles, 2):
                pairs.append(dict(panel=split, cell=cell, left=left, right=right,
                                  same_sha=models[left] == models[right],
                                  **report._paired(grouped[left], grouped[right])))
    return results, pairs


def _markdown(frozen, gens, results, pairs):
    adopted = [r["generation"] for r in gens if r["accepted"]]
    summary = {(r["panel"], r["role"]): r for r in results if r["cell"] == "all"}
    policy = summary["evaluation", "champion"]
    bc = summary["evaluation", "bc"]
    changes = ("第 " + "、".join(map(str, adopted)) + " 轮通过采纳") if adopted else "没有候选通过采纳，保留初始 BC"
    lines = [
        "# 中心区域 DAgger 连续采集实验",
        "",
        f'实验标识为 {report._text(frozen["experiment"])}，训练种子为 17。共完成 {len(gens)} 轮更新，'
        f'{changes}。冻结采纳策略命中 {policy["hits"]}/{policy["n"]}，'
        f'初始 BC 命中 {bc["hits"]}/{bc["n"]}，命中数变化为 {policy["hits"]-bc["hits"]:+d} 例。',
        "",
        "从初始行为克隆策略（BC）出发，上一轮候选负责下一轮采集与训练初始化，即使候选未获采纳也继续学习。"
        "部署策略仅按原配对门槛更新。沿用历史 12 轮训练、内部验证和采纳清单。各策略只在零档采用 0.25 的参考阻力权重。",
        "",
        "目标航程为 [2225, 2275) km，末速为 [1400, 1500) m/s。每个新面板在四个象限等量抽样，"
        "同一任务共享目标和 L2 扰动场。命中要求完成飞行，航程和末速绝对误差分别不超过 5 km 和 25 m/s。"
        "全部任务计入命中率和平均回报，末端平均绝对误差只统计完整飞行。",
    ]
    for split, title, note in (
        ("evaluation", "冻结策略配对评价",
         "第 12 轮候选与末轮平衡权重模型从同一个第 11 轮模型出发，使用相同数据。平衡版取消末轮新数据固定占半的分配，"
         "保留分格、扰动场、任务和有效标签的权重规则，继续对教师命中而学生未命中的场景加权。"
         "平衡版只用于消融，不参与采纳。"),
        ("heads", "旧版第 12 轮双输出头诊断",
         "以初始 BC 为参照，分别移入旧版未获采纳候选的初始计划头、后续修正头，并与两个头均替换的旧候选对照。"
         "更换初始计划可能改变后续状态分布，两个单头效果不能直接相加。")):
        lines += ["", "## " + title, "", note, "",
                  "| 策略 | 命中 | 命中率及 95% 区间 | 平均回报 | 飞完未命中 | 认证拒绝 | 执行拒绝 | 气动域退出 | 物理越限 | 航程误差 km | 末速误差 m/s |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for role in ROLES[split]:
            r = summary[split, role]
            lines.append(f'| {LABEL[role]} | {r["hits"]}/{r["n"]} | {report._ci(r)} | {r["mean_G"]:.4f} | '
                         f'{r["completed"]-r["hits"]} | {r["certification_rejected"]} | {r["execution_rejected"]} | '
                         f'{r["domain_exit"]} | {r["physical"]} | {report._num(r["mae_range_km"])} | '
                         f'{report._num(r["mae_speed_mps"])} |')
        lines += ["", "| 左侧减右侧 | 救回 | 损失 | 命中率差及 95% 区间（百分点） | 回报差 | 新增越限 | 同一模型 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for p in pairs:
            if p["panel"] == split and p["cell"] == "all":
                lines.append(f'| {LABEL[p["left"]]} − {LABEL[p["right"]]} | {p["gained"]} | {p["lost"]} | '
                             f'{100*p["hit_rate_delta"]:+.2f} [{100*p["hit_low95"]:.2f}, {100*p["hit_high95"]:.2f}] | '
                             f'{p["mean_G_delta"]:+.4f} | {p["new_physical"]} | {"是" if p["same_sha"] else "否"} |')
    lines += ["", "## 逐轮采纳记录", "",
              "采集列为上一代学生在当轮采集任务上的表现（分母 160 为拟合集，192 含 32 例内部验证）。"
              "其余统计取自当轮独立配对采纳任务。各轮任务不同，"
              "不可把相邻轮次的命中率变化解释为同一组任务上的策略增益。空缺表示未记录。",
              "", "| 轮次 | 采集命中 | 原采纳策略 | 新候选 | 救回 | 损失 | 回报差 | 采纳结果或拒绝原因代码 |",
              "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for g in gens:
        train = "—" if g["collector_n"] is None else f'{g["collector_hits"]}/{g["collector_n"]}'
        reason = "采纳" if g["accepted"] else report._text(g["reasons"])
        lines.append(f'| {g["generation"]} | {train} | {g["parent_hits"]}/{g["parent_n"]} | '
                     f'{g["candidate_hits"]}/{g["candidate_n"]} | {g["rescued"]} | {g["lost"]} | '
                     f'{g["mean_G_delta"]:+.4f} | {reason} |')
    lines += ["", "## 解释范围", "",
              "相同 SHA-256 的角色各自执行配对飞行，重复评价不增加独立模型数量。新面板不参与采纳。"
              "汇总命中率和配对差值使用 Hoeffding 95% 区间，分格命中率采用 Wilson 区间。"
              "区间只覆盖任务抽样的不确定性，未做多重比较校正。单一种子无法衡量训练随机性，结果仅适用于该中心区域。"]
    return ("\n".join(lines) + "\n").encode("utf8")


def render(panels, history, frozen):
    """Return publication bytes only after all tasks and the policy lineage agree."""
    try:
        models = frozen["models"]
        check(set(models) == set().union(*ROLES.values()) and all(_sha(h) for h in models.values())
              and models["bc"] == design.BC and models["old12"] == design.OLD12,
              "invalid frozen models")
        gens = _generations(history, models)
        check(gens[0]["candidate"] == design.FIRST, "wrong historical candidate")
        cases, aligned = _align(panels, frozen)
        results, pairs = _tables(panels, aligned, models)
        return {"cases.csv": report._csv(cases), "paired.csv": report._csv(pairs),
                "results.csv": report._csv(results), "generations.csv": report._csv(gens),
                "report_zh.md": _markdown(frozen, gens, results, pairs)}
    except (KeyError, TypeError, AttributeError, OverflowError, evidence.InvalidScientificOutcome) as exc:
        raise ValueError(f"invalid sequential evidence: {exc}") from exc
