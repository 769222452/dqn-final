"""Build a self-contained, offline report from a complete verified archive."""
from __future__ import annotations
from collections import Counter
import argparse
import csv
from pathlib import Path
import json
import statistics as st

from .protocol import check
from .support import support
from .audit import evaluate, write


def lines_for_summary(report):
    for place, phase in (("初始计划","initial"),("首次合格改动","correction")):
        for group,label in [("all","全组"),("history128","长期失败样本"),("control_success","早期成功对照"),
                            ("near","早期近界"),("far","早期远界"),("missing","早期标签缺失")]:
            a = report["summary"][phase][group]["teacher_vs_student"]
            n = f'{a["evaluated"]}/{a["expected"]}'
            if not a["evaluated"]:
                yield f"| {place} | {label} | {n} | — | — | — | — | — |"
                continue
            counts = " / ".join(str(a["signs"].get(k,0)) for k in ("positive","zero","negative"))
            ci=a["ci"]
            interval="—" if ci is None else f"[{ci[0]:+.5f}, {ci[1]:+.5f}]"
            yield (f'| {place} | {label} | {n} | {a["student"]["hit"]} → {a["teacher"]["hit"]} | '
                   f'{a["rescued"]} / {a["lost"]} | {counts} | {a["mean"]:+.5f} | {interval} |')


def make_report(report, supplement):
    r=report["rows"]
    hard=[x for x in r if x["valid"] and x["hard"]]
    initial=[x for x in hard if x["slot"]=="initial"]
    later=[x for x in hard if x["slot"]=="correction"]
    check(len(later)==len(initial)==14 and not report["interim"],"complete hard panel required")
    meas=supplement["measurements"]
    check(meas["paired_14"]["correction"]["positive_projection"]==14 and
          meas["paired_14"]["correction"]["closer_than_keep"]==13 and
          meas["paired_14"]["initial"]["prior_matches"]=={9:14} and
          meas["paired_14"]["correction"]["prior_observations"]=={0:14},"recheck interpretation")
    check(all(x["teacher"]["failure_category"]==x["student"]["failure_category"]=="COMPLETED_MISS"
              for x in hard),"recheck hard panel outcomes")
    tr=report["summary"]["correction"]["history128"]
    b=tr["teacher_vs_student"]
    a=tr["teacher_vs_keep"]
    c=tr["keep_vs_student"]
    check(b["signs"]==dict(positive=3,negative=8,zero=3) and a["signs"]==dict(positive=8,negative=4,zero=2),
          "unexpected comparisons")
    gains=[x for x in later if x["teacher_vs_student"]["delta_G"]>0]
    best=[x for x in gains if x["teacher_vs_keep"]["delta_G"]>0]
    check(len(best)==3,"check three-way result")
    teacher_helps=[x for x in later if x["teacher_vs_keep"]["delta_G"]>0]
    small=sum(x["teacher_vs_student"]["delta_G"] for x in gains)
    largest=max(x["teacher_vs_student"]["delta_G"] for x in gains)
    rescued=sorted({x["case"] for x in r if x["valid"] and x["teacher_vs_student"]["rescued"]})
    lost=sorted({x["case"] for x in r if x["valid"] and x["teacher_vs_student"]["lost"]})
    change=meas["historical128"]["all"]
    correction=[x for x in r if x["slot"]=="correction" and x["valid"]]
    keep_gains=[x["case"] for x in correction if x["keep_vs_student"]["rescued"]]
    check(rescued==keep_gains==["ld_130054_F"] and not lost,"check distinct rescue cases")
    sensitivity=st.mean(x["teacher_vs_student"]["delta_G"] for x in correction
                        if x["case"] not in rescued)
    lines=[
        "# 32 场景真实认证仿真配对续飞",
        "",
        "本次核查的 14 个长期失败样本中，学生已经取得相当一部分教师建议对应的收益。教师在部分状态下确实优于保持，但直接换成教师建议没有把其中任何一例变成成功。其余 114 例仅做历史标签复核。",
        "",
        "云端作业 39579071 在 2026 年 12 月 16 日 14:48:00 至 15:31:13 运行 43 分 13 秒，48 核，正常结束。初始位置 32 × 2 条，修正位置 26 × 3 条，共 142 条。58 个学生基线均通过历史重放核对。所有结果来自仿真。",
        "",
        "## 先看三方配对",
        "",
        "同一行的三个结果来自同一完整仿真快照。每条分支只替换本次计划，下一次决策由冻结 v9 依据各分支当时的状态继续。保持指本次继续沿用上一计划。回报越高越好。",
        "",
        "| 长期失败样本的首次合格改动 | 正 / 零 / 负 | 平均回报差 | 95% 配对区间 |",
        "|---|---:|---:|---:|",
    ]
    for title,m,reverse in [("教师 − 学生",b,1),("教师 − 保持",a,1),("学生 − 保持",c,-1)]:
        counts=[m["signs"].get(k,0) for k in ("positive","zero","negative")][::reverse]
        lo,hi=[reverse*v for v in m["ci"][::reverse]]
        lines.append(f'| {title} | {" / ".join(map(str,counts))} | {reverse*m["mean"]:+.5f} | [{lo:+.5f}, {hi:+.5f}] |')
    lines+=["",
        f"- 8 例教师优于保持。其中 3 例教师也超过学生，另 5 例学生已经追平或超过教师。3 个正差中最大一个贡献了正差之和的 {largest/small:.1%}，不宜把三次正差视作均匀改善。",
        "- 6 例教师没有超过保持。其中 4 例比保持差，2 例与保持相同。不能把这些建议视作已验证的正收益训练目标。",
        f"- 首次替换后，{b['timing']['immediate']} 例在当前周期内出现执行差异，{b['timing']['later']} 例在下一周期或以后才出现差异，{b['timing']['same']} 例到终点仍有相同的执行记录。高层计划参数不同不一定改变实际轨迹。",
        "- 三项平均差的场景重采样区间均包括零。样本少，既不能证明教师稳定占优，也不能证明两种选择完全等效。",
        "",
        "## 学生模仿到了什么",
        "",
        "- 初始观测与目标在每例的拟合表里精确匹配 9 次。即使直接换成教师的初始计划，14 例仍全部正常完成但未命中，回报 6 增、2 平、6 降。初始计划模仿误差本身不足以解释失败。",
        "- 首次合格改动的观测没有在原 v9 拟合表内精确出现。按原修正头的归一化尺度衡量，14 例的学生改动与教师方向均为正投影，13 例比保持更接近教师。正投影是宽松的方向检查，不保证幅度一致。不能把未复现新标签称作已见样本记忆失败。",
        f"- 128 例的历史 R9 记录中有 127 例存在合格改动，其中首条方向正投影 125 例，比保持更接近教师 120 例。全部 {change['n']:,} 条合格改动中正投影 {change['same_direction']:,} 条，比保持更接近教师 {change['closer_than_keep']:,} 条。首条建议较容易模仿，后续是否具备任务收益仍缺少直接干预证据。",
        f"- 14 例受检建议中 {sum(x['clipped'] for x in later)} 条发生过裁剪，本次一律使用通过资格校验的可执行训练目标。没有把裁剪前的建议冒充学生能实现的目标。",
        "",
        "## 完整分母与分组",
        "",
        "长期失败样本与早期分组重叠，不能累加。比较方向均为教师减学生。正、零、负按原回报的符号计算，新增和损失按命中标志计算。未配对案例在原分母中保留，不按零收益计入均值。",
        "",
        "| 配对位置 | 分组 | 有效 / 原数 | 成功数 学生 → 教师 | 新增 / 损失 | 正 / 零 / 负 | 平均差 | 95% 区间 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *lines_for_summary(report),
        "",
        f"两次对照中唯一新增成功的案例都是 {rescued[0]}，没有原成功案例转为失败。这一例来自早期成功对照组，未进入 128 例。在首次修正处沿用原计划也能让它成功。两个时刻分别从原轨迹出发，不能把同一例算两次。",
        "",
        f"影响度检查显示，保留完整分母时首次修正的平均回报差为 {report['summary']['correction']['all']['teacher_vs_student']['mean']:+.6f}，单独移除这一例后其余 25 个配对的均值为 {sensitivity:+.6f}。后一项用于检查均值对单例的敏感程度，主统计保留原始全部记录。",
        "",
        "初始替换中有 2 例从物理越限变为认证拒绝，首次改动替换中有 1 例出现同类变化。两类失败都记为 −4，回报相同不表示失败原因相同。",
        "",
        "## 证据质量与结论边界",
        "",
        f"匹配记录 {report['status_counts'].get('MATCHED',0)} 对，无合格改动 {report['status_counts'].get('NO_QUALIFIED_CHANGE',0)} 例，重放不一致 {report['status_counts'].get('BASELINE_DRIFT',0)} 对。原始轨迹、请求序列、执行记录、状态抽样与终点分别复核。下表按组内有效配对报告结局。",
        "",
        "| 位置 | 分支 | 成功 | 完成未成功 | 认证拒绝 | 物理越限 | 其他中止 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for slot,place in (("initial","初始"),("correction","修正")):
        panel=[x for x in r if x["slot"]==slot and x["valid"]]
        for arm,title in (("student","学生"),("teacher","教师"),("keep","保持")):
            z=Counter(x[arm]["failure_category"] for x in panel if arm in x)
            if not z:
                continue
            counts=[z[k] for k in ("COMPLETED_HIT","COMPLETED_MISS","CERTIFICATION_REJECTED","PHYSICAL_CONSTRAINT_VIOLATION")]
            counts.append(sum(z.values())-sum(counts))
            lines.append(f'| {place} | {title} | {" | ".join(map(str,counts))} |')
    lines+=["",
        "32 例按 R1–R3 的拟合折记录选定，四组各 8 个不同扰动场景，未按新回报挑选。长期失败样本由其中 6 个早期近界案例和 8 个远界案例组成。历史教师成功的 4 个长期失败案例都没有入选。不能按 14 例的比例外推 128 例，也不能当作独立测试成绩。",
        "",
        "区间基于 10,000 次完整场景配对重采样，反映这批观察值的离散程度。分组有目的抽样、单个训练种子、同一案例重复分支及未模拟的其他决策时刻均限制结论。所有比较均为仿真内的局部干预，没有训练或采纳新模型。",
        "",
        "### 后续研究判据",
        "",
        "保留两个独立字段，分别表示教师标签是否合格、真实配对是否有正收益。把教师同时超过保持与学生的情况单列为待验证的学习差距，避免把教师比学生好但与保持等价的情况也算成教师贡献。若后续研究需要推断更广总体，应另行设计覆盖未抽中案例及其他时刻的验证，并与本次探索性分析分开。",
    ]
    return "\n".join(lines)+"\n"


def publish(args):
    doc=evaluate(args.root,args.ref,args.prior)
    extra=support(args.prior,args.labels,doc)
    text=make_report(doc,extra)
    template=Path(__file__).with_name("view.html").read_text(encoding="utf-8")
    page=template.replace("__DATA__",json.dumps(doc,allow_nan=False).replace("<","\\u003c"))
    write(args.out,doc)
    (args.out/"support.json").write_text(json.dumps(extra,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    (args.out/"report_ZH.md").write_text(text,encoding="utf8")
    (args.out/"paired32.html").write_text(page,encoding="utf8")
    print(doc["status_counts"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("root","ref","prior","out","labels"):
        parser.add_argument("--"+name,type=Path,required=True)
    publish(parser.parse_args())
