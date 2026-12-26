"""Audit the per-tile open curriculum and report each frozen evaluation separately."""
from collections import Counter, defaultdict
from math import isfinite

from . import contract, coverage_design as old, curriculum_design, curriculum_source
from . import evidence, open_design as plan, report, return_checkpoint, return_learning, return_lineage
from . import return_guard, return_panel, sequential_report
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
          and isinstance(gate["reasons"], list) and gate["accepted"] is (not gate["reasons"])
          and gate["reasons"].count("PARENT_HIT_LOSS")==int(lost>0),
          "invalid paired gate counts")
    if gate["accepted"]:
        check(b["hits"] >= a["hits"] and b["mean_G"] > a["mean_G"]
              and b["failed"] <= a["failed"] and b["physical"] <= a["physical"],
              "invalid acceptance")
    return n


_PERIOD_FIELDS = ("references", "branches", "skipped", "positive", "negative", "zero", "trainable")


def _check_returns(record, r):
    """Check the new open protocol before counting the batch or exporting tables."""
    n = _return_count(record)
    s = record["summary"]
    sch, results = s.get("schedule"), s.get("period_outcomes")
    b = return_learning.return_batch
    periods, quotas = b.SPEC["period_quotas"], b.SPEC["quotas"]
    check(isinstance(sch,dict) and sch.get("planned")==periods and isinstance(results,dict)
          and results.keys()==periods.keys() and "eligible_by_head" in s and "selected" in s,
          "missing open return schedule")
    planned = Counter((g,p,"joint" if joint else "axial") for p,g,joint in b._open_slots(r))
    order = [(g,p,m) for g in sorted(quotas) for p in sorted(periods) for m in ("axial","joint")]
    support = sch.get("support",[])
    check(len(support)==len(order), "incomplete group-by-period breakdown")
    actual, selected, support_by_head = Counter(), Counter(), Counter()
    for key, row in zip(order,support,strict=True):
        g,p,m = key
        a = row.get("actual")
        check(type(a) is int and a>=0 and row==dict(group=g,period=p,moves=m,planned=planned[key],
              actual=a,shortfall=max(0,planned[key]-a)), "invalid return schedule row")
        actual[p] += a
        if a:
            selected[g] += a
            support_by_head[g,"plan" if p=="initial" else "correction",m] += a
    check(sch.get("actual")==dict(actual) and dict(selected)==s["selected"]
          and sch.get("shortfall")=={p:max(0,v-actual[p]) for p,v in periods.items()}
          and sch.get("group_shortfall")=={g:max(0,v-selected[g]) for g,v in quotas.items()}
          and s.get("support")==[dict(group=g,head=h,moves=m,n=a)
                                 for (g,h,m),a in sorted(support_by_head.items())],
          "return counts disagree with schedule")
    reasons = sch.get("fallback_reasons")
    check(isinstance(reasons,dict)
          and reasons.keys()<={"period_unreached","group_shortfall","reach_swap"}
          and all(type(v) is int and 0<v<=b.CASES for v in reasons.values())
          and reasons.get("period_unreached",0)>=sum(sch["shortfall"].values())
          and sum(reasons.values())>=sum(row["shortfall"] for row in support),
          "invalid fallback accounting")
    totals = Counter()
    for p, data in results.items():
        check(set(data)==set(_PERIOD_FIELDS) and all(type(v) is int and v>=0 for v in data.values())
              and data["references"]==actual[p]
              and data["branches"]+data["skipped"]==b.ATTEMPTS*actual[p]
              and data["branches"]==data["positive"]+data["negative"]+data["zero"]
              and data["trainable"]<=data["positive"]+data["negative"], "invalid period outcomes")
        totals.update(data)
    check(all(totals[k]==s[k] for k in _PERIOD_FIELDS)
          and results["initial"]["trainable"]==s["eligible_by_head"].get("plan",0),
          "return period totals disagree")
    _check_solver(record["updates"])
    return n


def _check_solver(updates):
    cfg = return_learning.return_actor.SPEC
    for head in ("plan","correction"):
        update = updates[head]
        sol = update.get("solver")
        check(isinstance(sol,dict) and type(sol.get("legacy_changed")) is bool and
              type(sol.get("attempts")) is int and type(sol.get("feasible")) is int and
              0<=sol["feasible"]<=sol["attempts"], "missing return solver trace")
        changed = update["changed"]
        check(changed==(sol["feasible"]>0)
              and sol.get("method") in (("legacy","projection","neutral","guarded_gradient") if changed else ("unchanged",))
              and sol.get("status") in (("updated",) if changed else
                  (("no_verified_improvement","zero_proposal") if update["n"] else ("no_informative_pairs",)))
              and 0<=update["max_bad_projection"]<=cfg["tolerance"]
              and 0<=update["logit_bound"]<=cfg["max_logit_change"]+cfg["tolerance"]
              and (0<=update["loss_after"]<update["loss_before"] if changed
                   else update["loss_after"]==update["loss_before"])
              and (changed and update["loss_after"]<=sol["legacy_loss"] if sol["legacy_changed"]
                   else sol["legacy_loss"] is None), "inconsistent return solver result")


def _check_challenge(event, screen, candidates, receipts):
    """Bind both training proposals even when neither one survives the paired screen."""
    from .return_memory import SENTINELS
    summary = event["returns"]["summary"]
    memory = summary.get("memory")
    check_run = event.get("challenge")
    if not memory or not memory["references"]:
        check(check_run is None, "unexpected training challenge")
        return 0
    check(isinstance(check_run, dict), "missing training challenge")
    choice = check_run.get("chosen")
    proposal = "fresh" if choice == "fresh" else "protected"
    controls = min(SENTINELS, summary["selected"].get("student_hit",0))
    count = 2*(memory["references"]+controls)
    check(choice in ("fresh","protected","collector") and check_run.get("collector")==event["collector"]
          and type(check_run.get("flights")) is int and check_run["flights"]==count
          and check_run.get(proposal)==screen["proposal"] and screen["choice"]!="imitation"
          and (choice!="collector" or screen["choice"]=="collector"),
          "wrong proposal or training challenge ledger")
    other = check_run.get("protected" if proposal=="fresh" else "fresh")
    receipt = check_run.get("receipt")
    check(sequential_report._sha(other) and other not in candidates
          and sequential_report._sha(receipt) and receipt not in receipts,
          "reused training challenge checkpoint or receipt")
    candidates.add(other)
    receipts.add(receipt)
    updates = check_run.get("updates")
    check(isinstance(updates,dict) and set(updates)=={"plan","correction"},
          "missing fresh training updates")
    vetoes = 0
    for head, u in updates.items():
        check(isinstance(u,dict) and u.get("head")==head and "retention" not in u
              and type(u.get("n")) is int and u["n"]==summary["eligible_by_head"].get(head,0)
              and type(u.get("changed")) is bool and (u["n"] or not u["changed"])
              and sequential_report._sha(u.get("before_sha256")) and sequential_report._sha(u.get("after_sha256"))
              and u["changed"]==(u["before_sha256"]!=u["after_sha256"])
              and type(u.get("veto_only",0)) is int
              and 0<=u.get("veto_only",0)<=memory["eligible_by_head"].get(head,0),
              "invalid fresh update "+head)
        vetoes += u.get("veto_only",0)
    check(vetoes<=memory["negative"], "more negative guards than measured negatives")
    _check_solver(updates)
    return count


_GUARD_COUNTS = ("success_states","hard","rank","teacher_states","conflict_repairs","rejected")
_GUARD_METRICS = ("teacher_loss","teacher_after","projected_gradient","directional","hard_logit_shift",
                  "max_shift","joint_fit_drift","joint_retest_drift")


def _check_retention(record, by_cell):
    """Reconcile the protection proof with fit-only coverage and the measured retests."""
    spec = return_guard.SPEC
    eps = spec["tolerance"]
    def finite(x):
        return type(x) in (float, int) and isfinite(x)
    blend = record.get("retention")
    visits = sum(by_cell.values(), Counter())
    references = record["summary"].get("memory", {}).get("references", 0)
    check(isinstance(blend, dict) and sequential_report._sha(blend.get("context"))
          and sequential_report._sha(blend.get("raw"))
          and type(blend.get("retests")) is int and 0 <= blend["retests"] <= references
          and type(blend.get("cases")) is int and blend["cases"] == visits["student_hits"]+blend["retests"]
          and finite(blend.get("fraction"))
          and blend["fraction"] in {0., *(2.**-i for i in range(spec["blend_steps"]+1))},
          "invalid imitation blend or success count")
    within = True
    for source, count in (("fit", visits["student_hits"]), ("retest", blend["retests"])):
        key = source+"_drift"
        cap = spec["blend_"+source]
        raw = blend.get("raw_"+key, None if blend["cases"] else 0.)
        check(finite(raw) and 0 <= raw <= 1 and finite(blend.get(key)) and 0 <= blend[key] <= cap
              and (count or raw == blend[key] == 0.)
              and (blend["fraction"] != 1. or raw == blend[key])
              and (blend["fraction"] != 0. or blend[key] == 0.), "invalid protected imitation drift")
        within = within and raw <= cap
    check(within == (blend["fraction"] == 1.), "unexpected imitation blend")
    for head, cycles in (("plan",1),("correction",24)):
        update = record["updates"][head]
        proof = update.get("retention")
        attempts = update["solver"]["attempts"]
        check(isinstance(proof,dict) and proof.get("context") == blend["context"]
              and all(type(proof.get(k)) is int and proof[k]>=0 for k in _GUARD_COUNTS)
              and all(finite(proof.get(k)) for k in _GUARD_METRICS)
              and proof["success_states"] == blend["cases"]*cycles
              and proof["hard"] == min(spec["rank_limit"],proof["success_states"])
              and proof["rank"] <= proof["hard"] and proof["teacher_states"] == visits[head+"_labels"]
              and proof["conflict_repairs"] <= attempts+1 and proof["rejected"] <= attempts
              and proof["projected_gradient"] >= 0 and proof["directional"] <= eps
              and 0 <= proof["teacher_after"] <= proof["teacher_loss"]+eps
              and 0 <= proof["hard_logit_shift"] <= eps
              and 0 <= proof["max_shift"] <= spec["max_normalized_drift"]
              and 0 <= proof["joint_fit_drift"] <= (spec["blend_fit"] if visits["student_hits"] else 0.)
              and 0 <= proof["joint_retest_drift"] <= (spec["blend_retest"] if blend["retests"] else 0.)
              and (update["changed"] or (proof["teacher_after"] == proof["teacher_loss"]
                   and proof["max_shift"] == proof["hard_logit_shift"] == proof["directional"] == 0.)),
              "inconsistent retention proof "+head)


def _return_tables(history, lines):
    support, periods, solver, fallbacks = [], [], [], []
    retests, screens, cases, guards = [], [], [], []
    challenges = []
    for e in history:
        r, record = e["generation"], e["returns"]
        screen = e["screen"]
        challenge = e.get("challenge")
        proposal = "fresh" if challenge and challenge["chosen"]=="fresh" else "protected"
        if challenge:
            for arm in ("protected","fresh"):
                result = challenge["outcomes"][arm]
                kept = screen["passed"] and proposal==arm
                challenges.append(dict(round=r,arm=arm,collector=challenge["collector"],
                    model=challenge[arm],receipt=challenge["receipt"],flights=challenge["flights"]//2,
                    mean_G=result["mean_G"],rescued=len(result["rescued_ids"]),lost=len(result["lost_ids"]),
                    rescued_ids="|".join(result["rescued_ids"]),lost_ids="|".join(result["lost_ids"]),
                    reasons="|".join(result["reasons"]),choice=challenge["chosen"],screened=proposal==arm,
                    retained=kept,admitted=kept and e["gate"]["accepted"]))
        summary = dict(round=r, flights=screen["flights"], choice=screen["choice"],
                       proposal_source=proposal, fit_choice=challenge["chosen"] if challenge else "not_run",
                       selected=screen["selected"], passed=screen["passed"], admitted=e["gate"]["accepted"],
                       plan_digest=screen["proposal_vs_imitation"]["plan_digest"], receipt=screen["receipt"])
        metrics = dict(collector=screen["proposal_vs_collector"]["parent_metrics"],
                       imitation=screen["proposal_vs_imitation"]["parent_metrics"],
                       proposal=screen["proposal_vs_imitation"]["candidate_metrics"])
        for role, values in metrics.items():
            summary[role] = screen[role]
            summary[role+"_hits"] = values["hits"]
            summary[role+"_mean_G"] = values["mean_G"]
        for key in ("proposal_vs_imitation","proposal_vs_collector","imitation_vs_collector"):
            for field in ("lost","rescued","passed"):
                summary[key+"_"+field] = screen[key][field]
            summary[key+"_reasons"] = "|".join(screen[key]["reasons"])
        screens.append(summary)
        for i,p in enumerate(return_panel.sample(e["depths"], r)):
            pair = dict(round=r, case_id=p["case"]["case_id"], tile=p["tile"], cell=p["cell"],
                        range_km=p["range_km"], speed_mps=p["speed_mps"])
            for role in return_checkpoint.ROLES:
                x = screen["rows"][role][i]
                for field in ("hit", "G", "failure_category", "physical_violation"):
                    pair[role+"_"+field] = x[field]
            cases.append(pair)
        s = record["summary"]
        if "memory" in s:
            m=s["memory"]
            retests.append(dict(round=r,**{k:m[k] for k in ("references","branches","added","size",
                "positive","negative","zero","trainable","rescued","lost","sha256")},
                reserved=s["statuses"].get("reserved_for_retest",0),
                unreached=m["statuses"].get("unreached",0),unchanged=m["statuses"].get("unchanged",0)))
        reasons = s["schedule"]["fallback_reasons"]
        fallbacks.append(dict(round=r,**{k:reasons.get(k,0) for k in
                                        ("group_shortfall","reach_swap","period_unreached")}))
        columns = ("group","period","moves","planned","actual","shortfall")
        support.extend(dict(round=r,**{k:row[k] for k in columns}) for row in s["schedule"]["support"])
        for p in return_learning.return_batch.SPEC["periods"]:
            data = s["period_outcomes"][p]
            periods.append(dict(round=r,period=p,planned=s["schedule"]["planned"][p],
                                **{k:data[k] for k in _PERIOD_FIELDS}))
        for head in ("plan","correction"):
            u = record["updates"][head]
            blend = record["retention"]
            kept = proposal=="protected" and u["changed"] and screen["passed"]
            guards.append(dict(round=r,head=head,**{k:blend.get(k) for k in (
                "context","raw","cases","retests","fraction","raw_fit_drift","fit_drift",
                "raw_retest_drift","retest_drift")},
                **{k:u["retention"][k] for k in _GUARD_COUNTS+_GUARD_METRICS},
                proposed=u["changed"], screened=proposal=="protected", retained=kept,
                admitted=kept and e["gate"]["accepted"]))
            if proposal=="fresh":
                u = challenge["updates"][head]
            d = u["solver"]
            solver.append(dict(round=r,head=head,proposal_source=proposal,veto_only=u.get("veto_only",0),
                               n=u["n"],changed=u["changed"],status=d["status"],
                               method=d["method"],attempts=d["attempts"],feasible=d["feasible"],
                               last_sweep=d["path"][-1]["sweep"] if d["path"] else 0,
                               chosen_sweep=d["chosen_sweep"],legacy_changed=d["legacy_changed"],
                               legacy_loss=d["legacy_loss"],loss_before=u["loss_before"],
                               loss_after=u["loss_after"],max_bad_projection=u["max_bad_projection"],
                               logit_bound=u["logit_bound"]))
    late = [v for v in support if v["group"]=="both_miss" and v["period"]=="late"]
    lines.extend(["", "### 干预时段与回报更新", "",
                  f"师生双失任务计划在 624–1152 s 选取 {sum(a['planned'] for a in late)} 个参考状态，"
                  f"实际选取 {sum(a['actual'] for a in late)} 个。参考状态数不等于已执行分支数。",
                  "return_schedule.csv 按任务类型、时段和探索方式分列样本数。"
                  "return_fallbacks.csv 记录缺组、换组及未到达原时段的次数，同一任务可有多个原因。"
                  "return_periods.csv 分列实际分支、跳过的请求及合格标签。"
                  "return_solver.csv 对照同一批标签上的旧求解结果与最终更新。", ""])
    choices = Counter(s["choice"] for s in screens)
    reduced = sum(e["returns"]["retention"]["fraction"]<1 for e in history)
    lines.extend(["### 训练成功轨迹保护", "",
                  f"保护提案有 {reduced} 轮缩小了模仿学习的更新幅度。两个头使用相同的混合比例，"
                  "在当轮拟合命中和历史任务复测命中的观测上递推前一计划，限制计划偏移。"
                  "回报更新另检查教师标签误差、成功观测上的输出变化和投影约束。"
                  "每个头更新后再联合回放两个头，修正头一行记录最后的联合偏移。",
                  "return_retention.csv 仅记录保护提案，按轮和网络头列出混合比例、偏移、教师误差和约束检查。"
                  "观测固定时的计划回放不能证明闭环飞行仍会命中。", "",
                  "### 回报更新配对筛查", "",
                  f"每轮用 {return_panel.N} 个独立新任务配对比较采集模型、保护后的模仿模型与回报更新提案，"
                  f"共 {sum(s['flights'] for s in screens)} 架次。"
                  f"进入采纳的回报提案有 {choices['proposal']} 轮，模仿模型有 {choices['imitation']} 轮，"
                  f"沿用采集权重有 {choices['collector']} 轮。",
                  "任一命中丢失、平均回报下降，或任一任务新增物理越限、提前失败或指定拒绝类别，"
                  "均判该组比较未通过。回报提案须同时通过与模仿模型和采集模型的比较。"
                  "有训练复飞预选时，仅预选通过且独立筛查合格的回报提案可以替换采集权重。"
                  "无预选时，若回报提案未通过，可使用通过采集模型对照的模仿模型。其余情况沿用采集权重并保留训练记录。"
                  "独立采纳时保留原有规则，另要求逐例保住保留策略在该批任务中的所有命中。"
                  "筛查任务不参与拟合、课程推进和冻结评价。",
                  "return_screen.csv 记录逐轮模型、筛查结果与后续采纳。"
                  "return_screen_cases.csv 记录逐任务结果。return_solver.csv 描述筛查前的更新提案。", ""])
    files={"return_screen.csv":report._csv(screens), "return_screen_cases.csv":report._csv(cases),
           "return_retention.csv":report._csv(guards)}
    if challenges:
        files["return_challenge.csv"]=report._csv(challenges)
        lines.extend(["### 训练任务配对预选", "",
                      f"有 {len(challenges)//2} 轮复用采集模型的历史任务复测与当轮成功样本作为对照，"
                      f"为两个回报提案新增 {sum(a['flights'] for a in challenges)} 架次。"
                      "新样本提案使用未缩步的模仿模型和当轮新任务标签，历史复测负样本只约束有害方向。"
                      "return_challenge.csv 按轮和提案记录挽回、损失、回报、否决原因与后续筛查和采纳。"
                      "同一任务可能跨轮出现，训练复飞结果仅用于预选。",""])
    if retests:
        files["return_retests.csv"]=report._csv(retests)
        lines.extend([f"历史训练任务另有 {sum(x['references'] for x in retests)} 次当轮基准复飞，"
                      f"{sum(x['branches'] for x in retests)} 次候选复飞，"
                      f"{sum(x['trainable'] for x in retests)} 条新标签用于保护提案训练。"
                      "复测按次数统计，可能多次涉及同一任务，详见 return_retests.csv。",""])
    return {**files,"return_schedule.csv":report._csv(support), "return_periods.csv":report._csv(periods),
            "return_solver.csv":report._csv(solver), "return_fallbacks.csv":report._csv(fallbacks)}


def validate_history(history, frozen):
    return _validate(history, frozen, plan.ROUNDS)


def validate_pilot(history, frozen):
    return _validate(history, frozen, 3)


def _validate(history, frozen, rounds_expected):
    check(len(history) == rounds_expected and digest(history) == frozen["history_sha"]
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
        screen = return_checkpoint.validate(e, r)
        actors = {screen["imitation"], screen["proposal"]}
        check(actors.isdisjoint(candidates) and screen["receipt"] not in receipts,
              "reused screen checkpoint or receipt")
        candidates.update(actors)
        candidates.add(model)
        receipts.add(screen["receipt"])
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
        returns = _check_returns(e.get("returns"),r)
        _check_retention(e["returns"], by_cell)
        mem=e["returns"]["summary"].get("memory")
        prev=history[r-2]["returns"]["summary"].get("memory") if r>1 else None
        if mem is not None:
            check((r==1 or prev is not None) and mem["before"]==(prev["after"] if prev else digest([]))
                  and mem["size"]==(prev["size"] if prev else 0)+mem["added"]
                  and mem["references"]<=(prev["size"] if prev else 0),"memory ledger mismatch")
        else:
            check(prev is None,"dropped rescue memory")
        challenge_flights = _check_challenge(e,screen,candidates,receipts)
        receipt = e["returns"]["evidence"]
        check(receipt not in receipts and type(e["new_flights"]) is int
              and e["new_flights"] == 2*(plan.FIT+plan.HOLD+n)+returns+screen["flights"]+challenge_flights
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
                           fit_check_flights=challenge_flights,
                           screen_flights=screen["flights"], screen_passed=screen["passed"],
                           screen_choice=screen["choice"],
                           parent_hits=gate["parent_metrics"]["hits"],
                           candidate_hits=gate["candidate_metrics"]["hits"],
                           rescued=gate["rescued"], lost=gate["lost"], accepted=gate["accepted"],
                           retained=retained, reasons="|".join(gate["reasons"])))
    if rounds_expected == plan.ROUNDS:
        check(len(set(new)-set(_CENTER)) == plan.ROUNDS*12//4
              and all(new[k] == 100 for k in set(new)-set(_CENTER)), "unfinished training tiles")
    else:
        outer=set(new)-set(_CENTER)
        check(rounds_expected==3 and outer==set(history[0]['depths']['current'])
              and len(outer)==plan.WIDTH and all(new[k]==3*plan.BATCH for k in outer),
              "incomplete pilot tiles")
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
    files.update(_return_tables(history, lines))
    files["report_zh.md"] = ("\n".join(lines)+"\n").encode("utf8")
    return files
