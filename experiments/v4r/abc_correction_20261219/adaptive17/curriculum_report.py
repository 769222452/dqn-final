"""Read-only paired evaluation of the frozen four-direction curriculum."""
from collections import Counter

from . import contract as t, curriculum_design as design, curriculum_source, evidence, report
from . import sequential_report as seq, space
from .report import _check as check

ROLES = dict(start="中心第 11 轮", champion="采纳策略", latest="末轮候选", teacher="教师")
PAIRS = (("champion", "start"), ("latest", "start"), ("latest", "champion"),
         ("champion", "teacher"), ("start", "teacher"), ("latest", "teacher"))
DIRECTIONS = design.SIDES
GROUPS = dict(all="完整面板", opened="已开放", unopened="未开放外推", center="中心", outer="全部外侧",
              short="短航程", long="长航程", slow="低末速", fast="高末速")
CELLS = design.CELLS


def _history(history, frozen):
    models = frozen["models"]
    check(space.CENTER_ONLY and set(models) == set(ROLES) and models["teacher"] is None
          and all(seq._sha(models[k]) for k in ("start", "champion", "latest"))
          and models["start"] == curriculum_source.MODEL and models["champion"] == frozen["applied"]
          and frozen["teacher_sha"] == t.c.teacher_model()["sha256"], "wrong frozen curriculum models")
    check(t.digest(history) == frozen["history_sha"], "curriculum history drift")
    # The sequential lineage validator names the first collector 'bc'. Here it
    # is a trained center policy. No new BC fit or selection is performed.
    gens = seq._generations(history, dict(models, bc=models["start"]))
    previous = design.depths()
    planned = previous
    for stage, g in zip(history, gens, strict=True):
        depths = stage["depths"]
        check(g["collector_n"] == 192 and set(depths) == set(DIRECTIONS)
              and stage.get("progression_model", g["champion_before"]) == g["champion_before"]
              and (planned is None or depths == planned)
              and all(type(depths[d]) is int and previous[d] <= depths[d] <= min(3, previous[d]+1)
                      for d in DIRECTIONS),
              "invalid curriculum collection count or depths")
        g.update({d + "_depth": depths[d] for d in DIRECTIONS})
        g.update(fit_generation=design.ORIGIN+g["generation"], new_flights=stage.get("new_flights"))
        check(stage.get("fit_generation", g["fit_generation"]) == g["fit_generation"], "wrong fit generation")
        previous = depths
        planned = stage.get("next_depths")
    accepted = [g["generation"] for g in gens if g["accepted"]]
    check((planned is None or planned == previous) and frozen.get("depths", previous) == previous
          and frozen.get("accepted", accepted) == accepted, "inconsistent frozen course selection")
    return gens


def _groups(points, frozen, depths):
    expected = design.sample(design.depths(design.LIMIT), 0, "evaluation")
    check(len(points) == 672 and t.digest(points) == frozen["panel_sha"] == t.digest(expected),
          "wrong frozen panel")
    check(Counter(p["cell"] for p in points) == dict.fromkeys(CELLS, 42), "unbalanced curriculum cells")
    t.claim(points, set())
    groups = {k: [] for k in (*GROUPS, *CELLS)}
    for i, p in enumerate(points):
        direction, depth = p["direction"], p["depth"]
        groups["all"].append(i)
        groups[direction].append(i)
        groups[p["cell"]].append(i)
        if direction != "center":
            groups["outer"].append(i)
        active = direction == "center" or depth <= depths[direction]
        groups["opened" if active else "unopened"].append(i)
    return {k: idx for k, idx in groups.items() if idx}


def _align(points, rows, frozen, groups):
    """Join tasks by id before pairing, regardless of worker completion order."""
    check(set(rows) == set(ROLES), "wrong curriculum role inventory")
    limits = evidence.audit.validate_paired_config(t.c.CFG)
    opened = set(groups["opened"])
    cases, aligned = [], {}
    for role in ROLES:
        source = rows[role]
        index = {r["case_id"]: r for r in source}
        check(len(index) == len(source) == len(points), "duplicate or incomplete rows for " + role)
        aligned[role] = []
        for i, p in enumerate(points):
            case = p["case"]
            r = index[case["case_id"]]
            check(r["scenario_id"] == case["scenario_id"], "unpaired curriculum outcome")
            evidence._row(r, case, role, frozen, limits)
            aligned[role].append(r)
            cases.append(dict(role=role, cell=p["cell"], direction=p["direction"], depth=p["depth"],
                              opened=i in opened, policy_sha256=frozen["models"][role],
                              teacher_sha256=r["controller"].get("teacher_sha256"),
                              **{k: r[k] for k in seq.FIELDS}))
    return cases, aligned


def _tables(groups, aligned, frozen):
    results, pairs = [], []
    models = frozen["models"]
    for group, indices in groups.items():
        subset = {k: [aligned[k][i] for i in indices] for k in ROLES}
        for role, values in subset.items():
            metrics = report._metrics(values, cell=group in CELLS)
            results.append(dict(group=group, role=role, policy_sha256=models[role],
                                teacher_sha256=frozen["teacher_sha"] if role == "teacher" else None,
                                completed_miss=metrics["completed"]-metrics["hits"], **metrics))
        for left, right in PAIRS:
            pairs.append(dict(group=group, left=left, right=right, same_sha=models[left] == models[right],
                              **report._paired(subset[left], subset[right])))
    return results, pairs


def _markdown(frozen, gens, groups, results, pairs):
    stats = {(r["group"], r["role"]): r for r in results}
    contrasts = {(r["group"], r["left"], r["right"]): r for r in pairs}
    adopted = [str(g["generation"]) for g in gens if g["accepted"]]
    summary = ("第 " + "、".join(adopted) + " 轮通过采纳" if adopted else "没有候选通过采纳，保留起点策略")
    start, champion = stats["all", "start"], stats["all", "champion"]
    delta = contrasts["all", "champion", "start"]
    opened = len(groups["opened"])
    lines = [
        "# 四方向课程训练与冻结策略评价", "",
        f'在完整 672 例中，采纳策略命中 {champion["hits"]} 例，起点策略命中 {start["hits"]} 例。'
        f'相同目标和 L2 扰动下救回 {delta["gained"]} 例、损失 {delta["lost"]} 例，'
        f'命中数变化为 {delta["gained"]-delta["lost"]:+d} 例，平均回报变化为 {delta["mean_G_delta"]:+.4f}。',
        "",
        f'从中心实验第 11 轮学生出发，训练种子为 17。课程共更新 {len(gens)} 轮，{summary}。'
        "采集与训练沿用上一轮候选，实际采纳只看逐轮配对门槛。最终面板在选模前冻结，不参与训练或采纳。",
        "",
        "## 完整面板", "",
        "| 角色 | 命中 | 命中率及 95% 区间 | 平均回报 | 飞完未中 | 认证拒绝 | 执行拒绝 | 气动域退出 | 物理越限 | 航程误差 km | 末速误差 m/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role, label in ROLES.items():
        r = stats["all", role]
        lines.append(f'| {label} | {r["hits"]}/{r["n"]} | {report._ci(r)} | {r["mean_G"]:.4f} | '
                     f'{r["completed_miss"]} | {r["certification_rejected"]} | {r["execution_rejected"]} | '
                     f'{r["domain_exit"]} | {r["physical"]} | {report._num(r["mae_range_km"])} | '
                     f'{report._num(r["mae_speed_mps"])} |')
    lines += ["", "命中要求飞完 1200 s，航程和末速绝对误差分别不超过 5 km 和 25 m/s。"
              "命中率与平均回报保留全部失败案例。两项误差为完整飞行的平均绝对误差。",
              "", "| 左侧减右侧 | 救回 | 损失 | 命中率差及 95% 区间（百分点） | 回报差 | 新增越限 | 同一模型 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for left, right in PAIRS:
        p = contrasts["all", left, right]
        lines.append(f'| {ROLES[left]} − {ROLES[right]} | {p["gained"]} | {p["lost"]} | '
                     f'{100*p["hit_rate_delta"]:+.2f} [{100*p["hit_low95"]:.2f}, {100*p["hit_high95"]:.2f}] | '
                     f'{p["mean_G_delta"]:+.4f} | {p["new_physical"]} | {"是" if p["same_sha"] else "否"} |')
    lines += ["", "## 区域覆盖与配对结果", "",
              "中心航程为 [2225, 2275) km，末速为 [1400, 1500) m/s，按两个坐标中点划分四格。"
              "沿短航程、长航程方向每层扩展 12.5 km，沿低末速、高末速方向每层扩展 25 m/s。"
              "四个方向各预设三层，均保持另一坐标的中心范围。共 16 格，每格 42 例，不含角部区域。",
              "",
              f"按末轮训练时的开放层数，已开放部分包含中心和已进入课程的外侧格，共 {opened} 例。"
              "全部外侧和各方向均统计预设三层。分组存在重叠，不应相加。"
              "表中前四列策略成绩为命中数，救回、损失及回报差均以采纳策略相对起点计算。",
              "", "| 分组 | 任务数 | 起点 | 采纳 | 末轮 | 教师 | 救回 | 损失 | 命中率差（百分点） | 回报差 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    active = set(groups["opened"])
    for group, indices in groups.items():
        p = contrasts[group, "champion", "start"]
        label = GROUPS.get(group, group)
        if group in CELLS:
            label += "（已开放）" if indices[0] in active else "（外推）"
        counts = " | ".join(str(stats[group, k]["hits"]) for k in ROLES)
        lines.append(f'| {label} | {len(indices)} | {counts} | {p["gained"]} | {p["lost"]} | '
                     f'{100*p["hit_rate_delta"]:+.2f} | {p["mean_G_delta"]:+.4f} |')
    lines += ["", "## 逐轮采纳记录", "",
              "层数依次为短航程、长航程、低末速、高末速。采集命中取自上一代学生访问的 160 例拟合任务和 32 例内部验证任务。"
              "候选与当轮采纳前的策略使用另配的 192 例对比。各轮任务变化，跨轮差异同时受任务构成影响。"
              "扩展依据为采纳前策略在当轮拟合集中的表现。中心汇总和相应方向最外层均须至少有 10 例，"
              "命中率不低于 90%，且无中断或物理越限，下一轮该方向才能再扩展一层。",
              "", "| 轮次 | 开放层数 | 采集命中 | 原策略命中 | 候选命中 | 救回 | 损失 | 回报差 | 结果或拒绝原因代码 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for g in gens:
        depths = "/".join(str(g[d+"_depth"]) for d in DIRECTIONS)
        reason = "采纳" if g["accepted"] else report._text(g["reasons"])
        lines.append(f'| {g["generation"]} | {depths} | {g["collector_hits"]} | {g["parent_hits"]} | '
                     f'{g["candidate_hits"]} | {g["rescued"]} | {g["lost"]} | {g["mean_G_delta"]:+.4f} | {reason} |')
    lines += ["", "## 解释范围", "",
              "相同 SHA-256 的学生角色单独运行，不能算作独立训练重复。教师使用冻结教师模型。"
              "汇总命中率和配对差值采用 Hoeffding 95% 区间，逐格命中率采用 Wilson 区间。"
              "区间只反映任务抽样，未校正多重比较。单一种子的配对结果不能单独证明课程学习优于同预算混合训练，"
              "也不能据此判定任务物理不可达。",
              "", "各分组的全部六组配对统计见 paired.csv，逐例记录见 cases.csv。"
              f'实验标识为 {report._text(frozen["experiment"])}。']
    return ("\n".join(lines) + "\n").encode("utf8")


def render(points, rows, history, frozen):
    """Validate frozen identities, all denominators and lineage before emitting bytes."""
    try:
        gens = _history(history, frozen)
        groups = _groups(points, frozen, history[-1]["depths"])
        cases, aligned = _align(points, rows, frozen, groups)
        results, pairs = _tables(groups, aligned, frozen)
        return {"cases.csv": report._csv(cases), "results.csv": report._csv(results),
                "paired.csv": report._csv(pairs), "generations.csv": report._csv(gens),
                "report_zh.md": _markdown(frozen, gens, groups, results, pairs)}
    except (KeyError, TypeError, AttributeError, OverflowError, evidence.InvalidScientificOutcome) as exc:
        raise ValueError(f"invalid curriculum evidence: {exc}") from exc
