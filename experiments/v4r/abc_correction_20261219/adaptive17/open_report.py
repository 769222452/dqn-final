"""Audit the per-tile open curriculum and report each frozen evaluation separately."""
from collections import Counter, defaultdict

from . import contract, coverage_design as old, curriculum_design, curriculum_source
from . import evidence, open_design as plan, report, return_learning, return_lineage, sequential_report
from .contract import c, check, digest
from .coverage_report import check_labels, check_source, _return_count, _return_report

# Historical center counts are exact at quadrant level only.
_CENTER = {k: old.TILES[k]["cell"] for k in old.TILES if old.TILES[k]["cell"] in plan.CENTER}
_FIELDS = ("fit", "teacher_hits", "student_hits", "both_hit", "labelled_tasks",
           "teacher_only_usable", "raw_labels", "used_labels", "plan_labels",
           "correction_labels", "correction_tasks")
_PANELS = dict(historical="历史任务复测", fresh="新参考任务", extension="原网格外新任务")
_STATUS = dict(seen="入选模型训练范围", later="入选后新增", unseen="未训练")
_AREAS = dict(core="中心",short="短航程",long="长航程",slow="低末速",fast="高末速",
              short_fast="短航程高末速",long_fast="长航程高末速",
              short_slow="短航程低末速",long_slow="长航程低末速")


def tile_counts(visits):
    """Include the 16 central tiles even if a tile drew no new fit cases."""
    out = defaultdict(Counter)
    for tile in _CENTER:
        out[tile] = Counter()
    for a in visits:
        if a["split"] != "fit":
            continue
        tile = a["tile"]
        check(a["cell"] == _CENTER.get(tile, tile), "tile assignment changed")
        teacher, student = a["teacher_hit"], a["student_hit"]
        used = a["used"] > 0
        out[tile].update(fit=1, teacher_hits=int(teacher), student_hits=int(student),
                         both_hit=int(teacher and student), labelled_tasks=int(used),
                         teacher_only_usable=int(teacher and not student and used),
                         raw_labels=a["raw"], used_labels=a["used"], plan_labels=a["plan"],
                         correction_labels=a["correction"], correction_tasks=int(a["correction"] > 0))
    return {k: {f: v[f] for f in _FIELDS} for k, v in sorted(out.items())}


def _by_cell(tiles, current):
    check(len(current) == len(set(current)) == 12 and not set(current).intersection(_CENTER)
          and set(tiles) == set(_CENTER).union(current), "incomplete training tiles")
    by_cell = defaultdict(Counter)
    for tile, v in tiles.items():
        check(set(v) == set(_FIELDS) and all(type(n) is int and n >= 0 for n in v.values())
              and v["both_hit"] <= min(v["teacher_hits"], v["student_hits"])
              and v["teacher_hits"] + v["student_hits"] - v["both_hit"] <= v["fit"]
              and v["teacher_only_usable"] <= min(v["labelled_tasks"], v["teacher_hits"]-v["both_hit"])
              and max(v["plan_labels"], v["correction_tasks"]) <= v["labelled_tasks"] <= v["teacher_hits"]
              and v["labelled_tasks"] <= v["plan_labels"] + v["correction_tasks"]
              and v["used_labels"] == v["plan_labels"] + v["correction_labels"] <= v["raw_labels"]
              and v["correction_tasks"] <= v["correction_labels"], "inconsistent tile evidence")
        by_cell[_CENTER.get(tile, tile)].update(v)
    check(set(by_cell) == set(plan.CENTER).union(current)
          and all(v["fit"] == (5 if k in plan.CENTER else 25) for k, v in by_cell.items())
          and sum(v["fit"] for v in by_cell.values()) == plan.FIT, "invalid fit allocation")
    return by_cell


def _coverage(cell, counts, r, snap):
    m = snap["fit_metrics"][cell]
    sequential_report._summary(m, counts["fit"])
    shared = counts["both_hit"]
    teacher_only = counts["teacher_hits"] - shared
    student_only = counts["student_hits"] - shared
    labs = counts["labelled_tasks"]
    return dict(round=r, region=cell, block=snap["depths"]["block"], fit=counts["fit"],
                prior_center=plan.PRIOR.get(cell, 0), total_fit=snap["fit_totals"][cell],
                retained_hits=m["hits"], retained_failed=m["failed"], retained_physical=m["physical"],
                protected=cell in snap["protected"], mastery_evaluable=m["n"]>=10,
                mastery=curriculum_design._mastered(m) if m["n"]>=10 else "INSUFFICIENT_N",
                both_hit=shared, teacher_only=teacher_only,
                student_only=student_only, both_miss=counts["fit"]-shared-teacher_only-student_only,
                with_labels=labs, teacher_only_with_labels=counts["teacher_only_usable"],
                raw_labels=counts["raw_labels"], plan_labels=counts["plan_labels"],
                correction_labels=counts["correction_labels"], correction_tasks=counts["correction_tasks"],
                no_labels=labs == 0, no_teacher_only_example=counts["teacher_only_usable"] == 0)


def summarize(diag, r, snapshot):
    by_cell = _by_cell(tile_counts(diag["visits"]), snapshot["depths"]["current"])
    check(set(by_cell) == set(snapshot["fit_metrics"]), "missing retained fit outcomes")
    rows = []
    for k, item in sorted(by_cell.items()):
        row = _coverage(k, item, r, snapshot)
        for head in ("plan", "correction"):
            weights = diag["weights"]["train_"+head]["support"].get(k, {})
            row[head+"_weight"] = weights.get("mass", 0.)
            row[head+"_current_weight"] = weights.get("new_mass", 0.)
        rows.append(row)
    return rows


def _admission(event, r, prior):
    gate = event["gate"]
    points = plan.sample(event["depths"], r, "admit", event["groups"], prior=prior)
    assignment = plan.admission(event, r, points, prior=prior)
    check(gate["admission"] == assignment, "admission plan drift")
    n = len(points)
    a, b = gate["parent_metrics"], gate["candidate_metrics"]
    for m in (a, b):
        sequential_report._summary(m, n)
    sequential_report._summary(event["collector_metrics"], plan.FIT + plan.HOLD)
    rescued, lost = gate["rescued"], gate["lost"]
    check(type(rescued) is int and type(lost) is int and 0 <= rescued <= n-a["hits"]
          and 0 <= lost <= a["hits"] and rescued-lost == b["hits"]-a["hits"]
          and isinstance(gate["reasons"], list) and gate["accepted"] is (not gate["reasons"]),
          "invalid paired gate counts")
    if gate["accepted"]:
        check(b["hits"] >= a["hits"] and b["mean_G"] > a["mean_G"]
              and b["failed"] <= a["failed"] and b["physical"] <= a["physical"],
              "invalid acceptance")
    return n


def validate_history(history, frozen):
    check(len(history) == plan.ROUNDS and digest(history) == frozen["history_sha"]
          and frozen.get("hybrid") is True and frozen["return_protocol"] == digest(return_learning.SPEC),
          "incomplete history or protocol drift")
    latest = retained = curriculum_source.MODEL
    candidates, receipts = {latest}, set()
    prior = plan.PRIOR.copy()
    rounds, tiles, accepted = [], [], []
    new = Counter()
    for r, e in enumerate(history, 1):
        d, model = e["depths"], e["candidate"]
        lineage = return_lineage.parents(history[:r-1], latest, retained)
        check(type(e["generation"]) is int and e["generation"] == r
              and e["fit_generation"] == plan.ORIGIN + r and sequential_report._sha(model)
              and model not in candidates and lineage == e["lineage"]
              and e["collector"] == lineage["collector"]
              and e["champion_before"] == e["progression_model"] == retained, "incorrect lineage")
        candidates.add(model)
        check(d["block"] == 1+(r-1)//4 and (r == 1 or d == history[r-2]["next_depths"])
              and set(d["past"]) == {k for k, v in new.items() if k not in _CENTER and v == 100}
              and all(new[k] == ((r-1)%4)*25 for k in d["current"]), "wrong training block")
        by_cell = _by_cell(e["tiles"], d["current"])
        check(set(by_cell) == set(e["fit_metrics"]) and len(e["coverage"]) == len(by_cell),
              "fit metrics do not cover active cells")
        observed = {x["region"]:x for x in e["coverage"]}
        check(set(observed) == set(by_cell), "incomplete coverage")
        for k, counts in by_cell.items():
            expected = _coverage(k, counts, r, e)
            check(all(observed[k][f] == v for f, v in expected.items()), "coverage counts drift")
        n = _admission(e, r, prior)
        returns = _return_count(e.get("returns"))
        receipt = e["returns"]["evidence"]
        check(receipt not in receipts and type(e["new_flights"]) is int
              and e["new_flights"] == 2*(plan.FIT+plan.HOLD+n)+returns
              + plan.FIT*int(e["collector"] != retained), "flight ledger mismatch")
        receipts.add(receipt)
        for k, counts in by_cell.items():
            prior[k] = prior.get(k, 0) + counts["fit"]
        check(prior == e["fit_totals"] and set(prior) == set(e["groups"]),
              "cumulative fit counts drift")
        for tile, stats in sorted(e["tiles"].items()):
            xmin,xmax,ymin,ymax = plan.bounds(tile)
            k = _CENTER.get(tile, tile)
            new[tile] += stats["fit"]
            tiles.append(dict(round=r, block=d["block"], tile=tile, region=k,
                              range_lo=xmin, range_hi=xmax, speed_lo=ymin, speed_hi=ymax,
                              cumulative_new_fit=new[tile], **stats))
        gate = e["gate"]
        latest = model
        if gate["accepted"]:
            retained = model
            accepted.append(r)
        check(retained == e["champion_after"], "retention drift")
        rounds.append(dict(round=r, block=d["block"], fit=plan.FIT, hold=plan.HOLD,
                           admission=n, flights=e["new_flights"], open_tiles=len(new),
                           parent_hits=gate["parent_metrics"]["hits"],
                           candidate_hits=gate["candidate_metrics"]["hits"],
                           rescued=gate["rescued"], lost=gate["lost"], accepted=gate["accepted"],
                           retained=retained, reasons="|".join(gate["reasons"])))
    check(len(set(new)-set(_CENTER)) == plan.ROUNDS*12//4
          and all(new[k] == 100 for k in set(new)-set(_CENTER)), "unfinished training tiles")
    check(frozen["accepted"] == accepted and frozen["models"] == {"champion": retained}
          and frozen["applied"] == retained and frozen["depths"] == history[-1]["next_depths"]
          and frozen["teacher_sha"] == c.teacher_model()["sha256"], "wrong frozen model")
    return rounds, tiles


def _evaluation(points, rows, frozen, tiles):
    base = plan.panels()
    check(frozen["base_panel_sha"] == digest(base) and frozen["panel_sha"] == digest(points)
          and points == base + plan.extension(frozen["depths"]), "incomplete or altered evaluation plan")
    contract.claim(points, set())
    check(set(rows) == {"champion"}, "unexpected evaluation method")
    index = {a["case_id"]:a for a in rows["champion"]}
    check(len(index) == len(rows["champion"]) == len(points), "duplicate or missing outcome")
    last = max(frozen["accepted"], default=0)
    opened = {v["tile"] for v in tiles}
    seen = set(_CENTER).union(v["tile"] for v in tiles if v["round"] <= last and v["fit"] > 0)
    check(set(_CENTER) <= seen <= opened, "missing training tiles")
    expected = {"historical":set(old.TILES), "fresh":set(old.TILES), "extension":opened-set(old.TILES)}
    cases = []
    groups = defaultdict(list)
    limits = evidence.audit.validate_paired_config(c.CFG)
    for p in points:
        panel, case, tile = p["panel"], p["case"], p["tile"]
        check(panel in expected and tile in expected[panel], "wrong evaluation tile or panel")
        row = index.pop(case["case_id"], None)
        check(row is not None and case["scenario_id"] == row["scenario_id"], "unpaired task")
        evidence._row(row, case, "champion", frozen, limits)
        direction = p["direction"]
        part = "seen" if tile in seen else "later" if tile in opened else "unseen"
        broad = "corners" if direction in old.CORNERS else "axes" if direction in old.SIDES else "core"
        # A signed tile is its own cell. Count each task at most once per named group.
        for key in dict.fromkeys(["all", part, broad, direction, p["cell"], tile]):
            groups[panel, key].append(row)
        cases.append(dict(panel=panel, cell=p["cell"], tile=tile, direction=direction,
                          opened=tile in opened, seen_by_frozen=tile in seen, support=part,
                          policy_sha256=frozen["applied"], **{k:row[k] for k in sequential_report.FIELDS}))
    check(not index, "unmatched outcomes")
    for panel, keys in expected.items():
        check(len(groups.get((panel, "all"), ())) == plan.PER_TILE*len(keys)
              and all(len(groups.get((panel, k), ())) == plan.PER_TILE for k in keys),
              "evaluation denominator drift")
    results = [dict(panel=p, group=k, **report._metrics(v)) for (p,k),v in sorted(groups.items())]
    return cases, results, seen


def _totals(tiles, last):
    totals = {}
    for row in tiles:
        k = row["tile"]
        if k not in totals:
            totals[k] = dict(tile=k, region=row["region"], first_round=row["round"],
                             fit_through_selection=0, **dict.fromkeys(_FIELDS, 0))
        for key in _FIELDS:
            totals[k][key] += row[key]
        if row["round"] <= last:
            totals[k]["fit_through_selection"] += row["fit"]
    return [totals[k] for k in sorted(totals)]


def render(points, rows, history, frozen):
    rounds, tiles = validate_history(history, frozen)
    cases, results, seen = _evaluation(points, rows, frozen, tiles)
    last = max(frozen["accepted"], default=0)
    counts = {(m["panel"],m["group"]):m for m in results}
    status = "、".join(map(str, frozen["accepted"])) or "无"
    totals = _totals(tiles, last)
    new = [v for v in totals if v["tile"] not in _CENTER]
    lines = ["# 开放式航程与末速课程训练", "",
             f"训练种子 17，起点为第 {plan.ORIGIN} 代中心模型。共完成 {len(history)} 轮，采纳轮次为 {status}。",
             f"冻结第 {plan.ORIGIN+last} 代模型，其训练范围覆盖 {len(seen)} 格，含历史中心 16 格。"
             f"入选之后又开放 {len(totals)-len(seen)} 格，这些格子的新增数据没有进入冻结模型。",
             f"每轮新增 {plan.FIT} 个拟合任务和 {plan.HOLD} 个内部留出任务。"
             f"共扩展 {len(new)} 格，每格累计 4 批各 25 个拟合任务，共 {sum(v['fit'] for v in new)} 个。"
             f"其中 {sum(v['labelled_tasks'] for v in new)} 个任务有可用示范，"
             f"{sum(v['labelled_tasks']==0 for v in new)} 格没有可用示范。", "",
             "## 冻结模型评价", "",
             "历史任务用于同任务复测，新参考任务覆盖原 100 格，外圈任务只覆盖本轮课程实际打开的原网格外区域。"
             "三组分开计数，各组均保留未命中和提前失败。每格评价任务数为 "+str(plan.PER_TILE)+"。",
             "训练范围按入选前获得拟合任务的格子统计，历史中心按已有分区计入。"
             "训练覆盖不等于取得有效示范、掌握任务或证明物理可达。", "",
             "| 评价集 | 分组 | 命中 | 命中率 | 95% 区间 | 平均回报 | 提前失败 | 物理越限 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for panel, name in _PANELS.items():
        for key, label in {"all":"合计", **_STATUS, **_AREAS}.items():
            m = counts.get((panel,key))
            if m:
                lines.append(f"| {name} | {label} | {m['hits']}/{m['n']} | {m['hit_rate']:.2%} | "
                             f"{m['low95']:.2%} 至 {m['high95']:.2%} | {m['mean_G']:.4f} | "
                             f"{m['failed']} | {m['physical']} |")
    lines.extend(["", "中心与八个方向按目标位置划分，同一批任务另按训练覆盖分组，两种分组不能相加。"
                  "区间按组使用 Hoeffding 界，单种子不能说明训练重复性。历史复测结果仅作描述，"
                  "外圈结果取决于实际打开的格子，不能外推到全部未探索区域。", "",
                  "## 训练记录", "",
                  "training_tiles.csv 按轮按小格列出新拟合任务、教师和采集学生命中数与有效示范。"
                  "tile_totals.csv 只累计本次新增任务，另列截至采纳轮的样本数。"
                  "每个中心大格的 480 个历史拟合任务只在 coverage.csv 中计入累计数量。"
                  "中心大格每轮仅补 5 个任务，保留保护状态，单轮样本量不足以判定掌握。"
                  "每个保护格使用 12 对采纳任务，净少命中 1 例就会超过 2 个百分点的允许降幅。",
                  "generations.csv 记录各轮采纳、配对挽回和损失。cases.csv 给出逐任务终点，"
                  "results.csv 给出每个评价集的分组统计。"])
    files = {"cases.csv":report._csv(cases), "results.csv":report._csv(results),
             "generations.csv":report._csv(rounds), "training_tiles.csv":report._csv(tiles),
             "tile_totals.csv":report._csv(totals),
             "coverage.csv":report._csv([row for e in history for row in e["coverage"]])}
    files["return_learning.csv"] = _return_report(history, lines)
    files["report_zh.md"] = ("\n".join(lines)+"\n").encode("utf8")
    return files
