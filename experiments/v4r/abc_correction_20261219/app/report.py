"""Verify the chain of evidence and publish development-only comparisons."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter

from target_rl.plan_identity import content_hash, file_sha256
from . import paired_evidence as audit
from . import dual

from .admission import compare
from .batches import atom, check_stop, read_rows, save
from .contract import LABEL, NET, RULES, check, read
from .fitting import choose, dname, model_path, rname
from .longitudinal import DevelopmentLedger


def table(rows):
    stream = io.StringIO()
    fields = (
        "generation",
        "collection_hits",
        "collection_cases",
        "development_hits",
        "development_cases",
        "development_mean_G",
        "training_error",
        "internal_validation_error",
        "normalized_policy_difference",
        "decision",
        "next_generation",
        "model_sha256",
        "collection_parent",
        "admission_sha256",
        "collected_worker_seconds",
        "dev_worker_seconds",
        "gate_worker_seconds",
    )
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue().encode("utf-8-sig")


def trace(root, meta, design, arm, selection):
    d = root / arm
    hist = []
    models = {0: None}
    accepted = 0
    decisions = Counter()
    cases_run = 0
    ledger = DevelopmentLedger(design["dev"], experiment=meta["id"], arm=arm)
    from .runner import stopping, FINAL, exhausted_selection

    exhausted = selection["stop"] == "NO_NOVEL_LABELS"
    from .weighting import behavior_id
    from .stratify import scores

    mixed = meta["variant"] == "balanced"
    nfit = meta["design"]["plan"].get("fitted_cases", 600)
    if mixed:
        from .balanced import scores
        if 'bands' in design:
            from functools import partial
            from .l2_report import stratified
            scores = partial(stratified, bands=design["bands"])

    rows = {}
    collections = []
    for n in range(1, selection["generation"] + 1):
        check_stop(root)
        collector = n - 1 if mixed else accepted
        rec = read(d / f"generation_{n:02d}.json")
        note = read(d / f"admission_{n:02d}.json")
        check(
            rec["experiment"] == note["experiment"] == meta["id"]
            and rec["generation"] == note["generation"] == n
            and note["arm"] == arm
            and rec["admission_sha256"] == content_hash(note)
            and note["parent_generation"] == (accepted or None)
            and note["parent_sha256"] == (models[accepted]["sha256"] if accepted else None)
            and rec["collection_parent"] == (models[collector]["sha256"] if collector else None)
            and note["action"] == rec["decision"]
            and note["next_generation"] == rec["next_generation"],
            "changed generation history",
        )
        p = model_path(d, n)
        model = dual.verify(read(p))
        audit_loss = read(d / f"correction_{n:02d}.json")
        check(
            content_hash(audit_loss) == rec["correction_sha256"]
            and audit_loss["mode"] == meta["correction_mode"]
            and audit_loss["selected"] == model["sha256"]
            and audit_loss["dual_active"] == dual.is_dual(model),
            "changed correction record",
        )
        if meta["correction_mode"] == "dual":
            anchor = dual.verify(read(d / f"uniform_v{n:02d}.json"))
            extra = dual.verify(read(d / f"changed_v{n:02d}.json"))
            screen = audit_loss["screen"]
            check(
                dual.primary(model) == anchor
                and screen["reference"] == anchor["sha256"]
                and screen["auxiliary"] == extra["sha256"]
                and screen["passed"] == dual.is_dual(model)
                and (not screen["passed"] or model["dual"]["auxiliary_sha256"] == extra["sha256"]),
                "correction evidence mismatch",
            )
        check(
            model["sha256"] == note["candidate_sha256"] == rec["model_sha256"]
            and file_sha256(p) == rec["file_sha256"],
            "changed checkpoint",
        )
        models[n] = model
        if mixed:
            check(
                rec["collector_generation"] == (collector or None)
                and rec["admission_parent"] == note["parent_sha256"]
                and rec["admitted_policy"] == note["next_sha256"]
                and rec["latest_candidate"] == model["sha256"],
                "collection or admission drift",
            )
        train = design["train"][n - 1 if RULES["variants"][meta["variant"]]["refresh"] else 0]
        batches = [
            (rname(n - 1), LABEL, train, collector, rec["collection_sha256"]),
            (dname(n), NET, design["dev"], n, rec["development_sha256"]),
        ]
        if n > 1:
            gate = design["gate"][n - 2]
            check(note["evidence"]["cases"] == content_hash(gate), "changed paired cohort")
            batches.extend(
                [
                    (f"parent_v{n:02d}", NET, gate, accepted, note["evidence"]["parent_batch"]),
                    (f"candidate_v{n:02d}", NET, gate, n, note["evidence"]["candidate_batch"]),
                ]
            )
        checked = {}
        for name, method, cases, key, digest in batches:
            check_stop(root)
            check(
                file_sha256(d / name / "index.json") == digest
                and (d / name / "binding.json").is_file(),
                "altered or missing evidence",
            )
            checked[name] = read_rows(d, name, method, cases, meta, models[key])
            cases_run += len(cases)
        if n > 1:
            from .runner import adjusted_rule

            score = compare(
                checked[f"parent_v{n:02d}"],
                checked[f"candidate_v{n:02d}"],
                gate,
                rule=adjusted_rule(),
            )
            check(score == note["score"], "decision evidence changed")
        else:
            check(
                note["score"] is None and note["evidence"] is None, "unexpected initial comparison"
            )
        from .runner import transition

        accepted, action = transition(n, meta["variant"], accepted or None, note["score"])
        check(
            action == note["action"]
            and accepted == note["next_generation"]
            and models[accepted]["sha256"] == note["next_sha256"],
            "incorrect admission lineage",
        )
        classes = read(d / f"abc_v{n:02d}.json")
        visits = checked[rname(n - 1)]
        check(
            classes
            == dict(
                experiment=meta["id"],
                generation=n,
                arm=arm,
                model=model["sha256"],
                development=scores(checked[dname(n)], design["dev"]),
                collection_fit=scores(visits[:nfit], train[:nfit]),
                collection_holdout=scores(visits[nfit:], train[nfit:])
                if len(train) > nfit
                else None,
            ),
            "stratum summary drift",
        )
        weights = read(d / rname(n - 1) / "effective_weights.json")
        check(
            weights == rec["effective_weights"] == model["fit_identity"]["weighting"]
            and weights["new_fit_labels"] > 0,
            "weight evidence changed",
        )
        entry = model["fit_identity"]["plan_data"][-1]
        check(
            entry["cases_sha256"] == content_hash(train)
            and entry["index_sha256"] == rec["collection_sha256"]
            and entry["actor"] == rec["collection_parent"]
            and entry["collector_behavior"] == behavior_id(models[collector]),
            "collector identity mismatch",
        )
        collections.append(entry)
        check(
            collections == model["fit_identity"]["plan_data"], "candidate evidence history changed"
        )
        decisions[action] += 1
        hist.append(rec)
        stop = stopping(hist, models[n if mixed else accepted], collections, design)
        check(read(d / f"convergence_{n:02d}.json") == stop, "invalid stopping evidence")
        terminal = stop["status"] in FINAL
        check(
            terminal == (not exhausted and n == selection["generation"]),
            "wrong stopping generation",
        )
        dev = checked[dname(n)]
        check(
            sum(x["hit"] for x in dev) == rec["development_hits"]
            and math.isclose(
                sum(x["G"] for x in dev) / len(dev), rec["development_mean_G"], abs_tol=1e-12
            ),
            "changed development result",
        )
        # read_rows has verified this exact development binding and its model.
        ledger.add(
            dev,
            generation=n,
            cohort_sha256=content_hash(design["dev"]),
            model_sha256=model["sha256"],
            current_generation=accepted,
        )
        if n == selection["current"]["generation"]:
            rows = dev
    last = read(d / f"selection_{len(hist):02d}.json")
    check(stop["status"] == last["stop"], "last training decision changed")
    if exhausted:
        i = len(hist)
        panel = design["train"][i if RULES["variants"][meta["variant"]]["refresh"] else 0]
        last_collector = models[i if mixed else accepted]
        final_visits = read_rows(d, rname(i), LABEL, panel, meta, last_collector)
        cases_run += len(final_visits)
        last = exhausted_selection(
            d, meta, i + 1, last, last_collector, read(d / rname(i) / "effective_weights.json")
        )
        check(read(d / "no_novel_labels.json") == last, "terminal collection changed")
    check(
        accepted == selection["current"]["generation"]
        and choose(hist)["generation"] == selection["best_development"]["generation"]
        and last == selection,
        "selection drift",
    )
    if mixed:
        from .runner import model_pointer

        check(
            last["latest"] == model_pointer(d, hist, len(hist))
            and last["current"] == model_pointer(d, hist, accepted)
            and last["best_development"] == model_pointer(d, hist, choose(hist)["generation"]),
            "incorrect model pointer",
        )
    for filename, body in ledger.tables().items():
        atom(d / filename, body)
    atom(d / "generation_history.csv", table(hist))
    save(d / "model_selection.json", selection)
    return rows, dict(
        selection=selection,
        decisions=decisions,
        cases_run=cases_run,
        last_development_progress=ledger.last,
        development=audit.stratum_summary(rows),
    )


def finalize(root, meta, design, selected):
    entries = {}
    records = {}
    lines = [
        "# 分层训练与分层开发集配对报告",
        "",
        "0 和 1 是同一场景的两道题号，与 A、B、C 证据分层无关。各层和面积加权成绩见每组 abc_vNN.json。开发集参与监测和停止。下表列出实际保留版本，未打开正式测试集。",
        "",
        "NO_NEW_COLLECTION 表示下一批会重复相同策略与题单。NO_NOVEL_LABELS 表示已额外采集一批，但没有新增有效训练标签。两种情况均保留上次结果，不计为收敛。",
        "",
        "|组别|停止代|停止原因|保留代|开发集最高命中代|保留代命中|平均回报|拒绝候选次数|",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for arm, label in [("fixed", "固定"), ("morph", "变构")]:
        records[arm], entries[arm] = trace(root, meta, design, arm, selected[arm])
        a = selected[arm]
        item = entries[arm]
        dev = item["development"]
        lines.append(
            f"|{label}|{a['generation']}|{a['stop']}|{a['current']['generation']}|{a['best_development']['generation']}|"
            f"{dev['hits']}/{dev['cases']}|{dev['mean_G']:.6f}|{item['decisions']['RETAIN_PARENT']}|"
        )
    contrast = compare(records["fixed"], records["morph"], design["dev"], rule=RULES["admission"])
    del contrast["accepted"], contrast["reasons"]
    lo, hi = contrast["hit_ci"]
    lines += [
        "",
        f"仅变构命中 {contrast['gains']} 例，仅固定命中 {contrast['losses']} 例。"
        f"变构减固定的命中率差为 {100 * contrast['delta_hit']:.3f} 个百分点，"
        f"按场景配对重采样的描述性 95% 区间为 [{100 * lo:.3f}, {100 * hi:.3f}] 个百分点。",
        "",
        "该区间仅描述同一开发集上的差异。独立泛化效果尚未验证。",
        "",
        "## 固定开发集上的成功与回退",
        "",
        "各组 development_progress.csv 分别跟踪候选（candidate）与实际保留模型（current）。"
        "总计行的 stratum 和 dv_group 均为 all，其他行分层统计，不能重复相加。"
        "首次成功和恢复按各自历史判定，累计曾成功不代表单一模型的成绩。",
        "",
        "development_cases.csv 逐例保留失败分类与连续成功长度。"
        "保留同一父模型时 current 行标记 reused，引用原代记录，"
        "不新增案例、不增加连胜次数。首代和复用行的相邻变化留空。",
        "",
        "|组别|候选代|候选命中|本代首次成功|恢复|丢失|候选历代曾成功|保留代|保留历代曾成功|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in [("fixed", "固定"), ("morph", "变构")]:
        last = entries[arm]["last_development_progress"]
        c, a = last["candidate"], last["current"]
        changes = [str(c[k]) if c[k] is not None else "—" for k in ("recovered", "lost")]
        lines.append(
            f"|{label}|{c['generation']}|{c['hits']}/{c['n']}|{c['first_time']}|"
            f"{changes[0]}|{changes[1]}|{c['ever_hit']}|{a['model_generation']}|{a['ever_hit']}|"
        )
    save(
        root / "paired_development.json",
        dict(
            experiment=meta["id"],
            variant=meta["variant"],
            seed=meta["seed"],
            arms=entries,
            morph_minus_fixed=contrast,
            descriptive_only=True,
            test_used=False,
        ),
    )
    atom(root / "report_ZH.md", ("\n".join(lines) + "\n").encode("utf8"))
    return sum(v["cases_run"] for v in entries.values())
