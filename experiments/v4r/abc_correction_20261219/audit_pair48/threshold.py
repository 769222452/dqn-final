"""Offline six-plan interpolation measured only up to first discrete request divergence."""
import sys
from pathlib import Path

from . import diagnose as d

DEN = (512, 128, 32, 8, 4, 2, 1)


def point(base, endpoint, den):
    b, a = (d.np.asarray(x, float) for x in (base, endpoint))
    d.check(den in DEN and b.shape == a.shape == (6,) and d.np.isfinite((b, a)).all(),
            "invalid six-component segment")
    # Preserve the exact recorded endpoint even in cancellation-prone components.
    return a.copy() if den == 1 else b + (a-b)/den


def rows_for(n, s, p, plant):
    q = s["decision"]
    k = s["case"]["case_id"]
    d.check(s["case"]["split"] == "fit" and q["base"] == q["action"] and
            q["t"] == s["index"]*48, "wrong reference state")
    plans = {"base": q["base"]}
    for t in s["trials"]:
        d.check(t["full"] and k == t["case_id"] and (t["trial"], 1) not in plans,
                "incomplete, displaced or duplicate trial")
        for den in DEN:
            plans[t["trial"], den] = point(q["base"], t["action6"], den)
    codes = d.replay(s, p, plans, plant)
    rows = []
    for t in s["trials"]:
        for den in DEN:
            dt = d.first(codes["base"], codes[t["trial"], den])
            if den == 1:
                actual = t["action"][1]
                elapsed = None if actual is None else actual-q["t"]
                d.check(dt == (elapsed if elapsed is not None and elapsed < 48 else None),
                        "first departure disagrees with measured endpoint")
            rows.append(dict(round=n, case=k, index=s["index"], clock=q["t"],
                             trial=t["trial"], rescued_at_endpoint=t["hit"] == [False, True],
                             denominator=den, fraction=1/den, first_request_offset_s=dt,
                             changed_48s=dt is not None))
    return rows


def counts(rows):
    """Any changed *rescuing* branch counts once for a rescuable state."""
    d.check(len({(x["case"], x["index"], x["trial"]) for x in rows}) == len(rows)
            and len({x["denominator"] for x in rows}) == 1, "duplicate or mixed step")
    out = {}
    for key, seq in (("all", rows), ("rescued", [x for x in rows if x["rescued_at_endpoint"]])):
        out[key+"_trials"] = len(seq)
        out[key+"_changed_trials"] = sum(x["changed_48s"] for x in seq)
        out[key+"_states"] = len({(x["case"], x["index"]) for x in seq})
        out[key+"_changed_states"] = len({(x["case"], x["index"]) for x in seq if x["changed_48s"]})
    return out


def main(src, prev, dest):
    pack = d.read(src/"audit_576.json.gz")
    probes = d.read(src/"raw48_audit.json.gz")
    evidence = d.read(prev/"paired_check.json.gz")
    d.check(pack["experiment"] == evidence["identity"]["id"], "experiment mismatch")
    plant = d.Model(d.c.CFG)
    details = []
    for n, (r, event) in enumerate(zip(pack["rounds"], evidence["history"], strict=True), 1):
        d.check(r["round"] == "r%02d" % n and n == event["generation"] and
                d.digest(probes[str(n)]["raw"]) == event["returns"]["retention"]["raw"],
                "unbound round")
        for s, p in zip(r["samples"], probes[str(n)]["probes"], strict=True):
            details.extend(rows_for(n, s, p, plant))
    summary = []
    for den in DEN:
        stats = counts([x for x in details if x["denominator"] == den])
        d.check((stats["all_trials"], stats["all_states"], stats["rescued_trials"],
                 stats["rescued_states"]) == (186, 48, 28, 17), "incomplete fixed sample")
        summary.append(dict(denominator=den, fraction=1/den, **stats))
    dest.mkdir(parents=True, exist_ok=True)
    d.write(dest/"threshold.csv", summary)
    d.write(dest/"threshold_branch.csv", details)
    lines = ["# 六维计划插值与离散请求首次变化", "",
             "从同一采集状态的原计划出发，沿已实飞的替代计划方向插值。每个幅度都与基准独立比较，只检查本决策窗内 0、12、24、36 s 的离散升力增量与变构档位联合请求。首次出现不同请求时停止解释该分支，空白表示当窗未分离。", "",
             "| 原计划至替代计划的比例 | 请求变化分支 / 186 | 涉及状态 / 48 | 已救回分支中请求变化 / 28 | 涉及可救回状态 / 17 |",
             "|---|---:|---:|---:|---:|"]
    for x in summary:
        frac = "1" if x["denominator"] == 1 else "1/"+str(x["denominator"])
        lines.append(f"| {frac} | {x['all_changed_trials']} | {x['all_changed_states']} | "
                     f"{x['rescued_changed_trials']} | {x['rescued_changed_states']} |")
    lines.extend(["", "救回仅指完整替代计划的实飞结果由失败变为成功。最后一列按任务与决策时刻去重，只统计至少一条已救回分支发生请求变化的状态。所有 186 个完整幅度的首次请求差异均已与原始证据核对。", "",
                  "这些比例作用于六维计划输出，不能换算成网络权重步长。请求变化不保证实际执行、轨迹或任务回报变化。中间幅度未复飞，无法判断能否救回。未在本窗分离也不能排除后续计划记忆产生影响。"])
    (dest/"threshold_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines[6:13]))


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
