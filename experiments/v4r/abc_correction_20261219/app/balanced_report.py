"""Post-selection audit. Original v8 outcomes only enter the retrospective comparison."""

import gzip, json
from .contract import check, read, file_sha256, RULES
from .batches import atom, save, read_rows
from .admission import compare
from .report import trace
from .balanced import scores
from .cohorts import I

V8_SUMMARY = "f504f969eb1571ec5c3accb670a886baf85a6d72589a8b2d573927f92c1ea12d"


def history(cases):
    path = I / "legacy_dev_v8.json.gz"
    check(file_sha256(path) == V8_SUMMARY, "unverified historical development evidence")
    arr = json.loads(gzip.decompress(path.read_bytes()))
    by = {r[0]: r for r in arr}
    check(
        len(by) == len(arr) == len(cases) == 800
        and set(by) == {z["original_case_id"] for z in cases},
        "wrong v8 task list",
    )
    result = []
    for z in cases:
        k, cat, ret, dd, dv, _, switches, t, _ = by[z["original_case_id"]]
        hit = cat == "COMPLETED_HIT"
        check(
            k == f"ld_{z['scenario']['seed']}_{z['support_band']}"
            and hit
            == (cat.startswith("COMPLETED_") and t == 1200 and abs(dd) <= 5 and abs(dv) <= 25),
            "invalid reference outcome",
        )
        result.append(
            dict(
                case_id=z["case_id"],
                scenario_id=z["scenario_id"],
                hit=hit,
                stratum=str(z["slot"]),
                failure_category=cat,
                G=ret,
                dD=dd,
                dV=dv,
                n_switches=switches,
            )
        )
    check(sum(x["hit"] for x in result) == 647, "unexpected reference total")
    return result


def paired(old, rows, cases):
    s = compare(old, rows, cases, rule=RULES["admission"])
    return {
        k: s[k] for k in ("gains", "losses", "net_hits", "delta_hit", "delta_G", "hit_ci", "G_ci")
    }


def check_point(root, meta, design, selection):
    """Replay the labels, model lineage, gates and deployment selection, including rejected collectors."""
    from .fitting import Aggregate
    from .contract import LABEL

    d = root / "morph"
    agg = Aggregate(True, meta, design["holdout"])
    previous = None
    for i in range(selection["generation"] + int(selection["stop"] == "NO_NOVEL_LABELS")):
        cases = design["train"][0]
        seq = read_rows(d, f"round_{i:02d}", LABEL, cases, meta, previous)
        agg.add(d, i, seq, cases, previous)
        if i == selection["generation"]:
            from .weighting import Projection

            w = Projection(
                agg.samples, agg.visit_keys, agg.groups, agg.st, agg.targets, agg.held, i + 1
            ).ledger
            check(
                w == read(d / f"round_{i:02d}/effective_weights.json") and w["new_fit_labels"] == 0,
                "incorrect data exhaustion",
            )
        else:
            check((d / f"policy_v{i + 1:02d}.json").is_file(), "missing candidate")
            previous, _ = agg.fit(d, i + 1)
    return trace(root, meta, design, "morph", selection)


def finalize(root, meta, design, selected):
    check(set(selected) == {"morph"} and meta["variant"] == "balanced", "wrong training arm")
    s = selected["morph"]
    development = design["dev"]
    rows, info = check_point(root, meta, design, s)
    smoke = s["profile"] == "smoke"
    details = dict(
        profile=s["profile"],
        test_used=False,
        formal_deployment=False,
        summary=info,
        development=scores(rows, development),
        experiment=meta["id"],
    )
    prefix = "小规模流程验证" if smoke else "变构 DAgger 开发评价"
    report = [
        f"# {prefix}",
        "",
        "种子 17 从随机权重拟合。R0 使用教师，其后使用最新一代学生采集，独立采纳集决定保留版本。未运行最终测试。",
        "",
        f"共完成 {s['generation']} 代，结束原因为 {s['stop']}。保留 v{s['current']['generation']}，开发集最佳为 v{s['best_development']['generation']}。",
        "",
    ]
    if smoke:
        report.append("小规模结果只验证数据流和认证执行，不估计任务成功率或收敛性。")
    else:
        old = history(development)
        details["historical_match"] = dict(
            sha256=V8_SUMMARY,
            reference=scores(old, development),
            retained=paired(old, rows, development),
        )
        delta = details["historical_match"]["retained"]
        report.append(
            f"保留策略在原 v8 开发集中命中 {details['development']['hits']}/800。相对原 647/800，救回 {delta['gains']} 例，损失 {delta['losses']} 例。该开发集参与监测和选模。"
        )
    report.extend(
        [
            "",
            "|代|采集学生|新增拟合标签|开发命中|采纳基准|决定|保留版本|",
            "|---|---|---:|---:|---|---|---|",
        ]
    )
    for n in range(1, s["generation"] + 1):
        g = read(root / "morph" / f"generation_{n:02d}.json")
        gate = read(root / "morph" / f"admission_{n:02d}.json")
        actor = f"v{n - 1}" if n > 1 else "教师"
        report.append(
            f"|{n}|{actor}|{g['effective_weights']['new_fit_labels']}|{g['development_hits']}/{g['development_cases']}|{gate['parent_generation'] or '—'}|{g['decision']}|{g['next_generation']}|"
        )
    save(root / "balanced_summary.json", details)
    atom(root / "report_ZH.md", ("\n".join(report) + "\n").encode())
    return info["cases_run"]


def verify(root, meta, design):
    done = read(root / "done.json")
    check(
        done["status"] == "COMPLETE"
        and done["experiment"] == meta["id"]
        and done["test_used"] is False
        and read(root / "identity.json") == meta
        and read(root / "cohorts.json") == design,
        "identity mismatch",
    )
    check(not list(root.rglob("errors")), "worker error")
    for k, h in done["files"].items():
        path = (root / k).resolve()
        check(path.is_relative_to(root) and file_sha256(path) == h, "artifact changed")
    check(
        finalize(root, meta, design, done["selected"])
        == done["flights"]
        == len(list(root.glob("morph/*/records/*.json.gz"))),
        "incomplete trajectories",
    )
    print("BALANCED_VERIFIED", done["experiment"], done["flights"])
