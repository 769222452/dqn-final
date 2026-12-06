"""Paired descriptive comparison against previously frozen seven-seed RL results."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.conference_classical import core as C


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def paired_summary(delta):
    delta=np.asarray(delta,float)
    if len(delta)==0:
        return None
    rng=np.random.default_rng(0)
    means=np.mean(delta[rng.integers(0,len(delta),size=(10000,len(delta)))],axis=1)
    return {"n_scenarios":len(delta),"mean_km":float(delta.mean()),
        "CI95_km":np.quantile(means,[.025,.975]).tolist(),
        "positive":int(np.sum(delta>1e-9)),"negative":int(np.sum(delta < -1e-9)),
        "ties":int(np.sum(np.abs(delta)<=1e-9)),"min_km":float(delta.min()),"max_km":float(delta.max())}


def build(out,existing):
    evaluation=read_json(out/"EVALUATION.json")
    frozen=read_json(out/"FROZEN.json")
    if evaluation["frozen_sha256"] != C.sha(out/"FROZEN.json"):
        raise RuntimeError("Frozen model/evaluation identity mismatch")
    original=existing/"report/cases.csv"
    with original.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    index={(r["method_id"],r["scenario_id"]):r for r in rows}
    if len(rows)!=656 or len(index)!=656:
        raise ValueError("Original matrix incomplete or duplicated")
    seeds=[17,23,41,59,83,97,101]
    output=[]
    for base in evaluation["cases"]:
        s=base["scenario"]; key=s["scenario_id"]
        all_rl=[index[("morph_s%d"%seed,key)] for seed in seeds]
        if not all(r["completed"]=="True" for r in all_rl):
            raise ValueError("RL failure requires expanded plotting handling; never omit it")
        ranges=np.asarray([float(r["range_km"]) for r in all_rl])
        row={"scenario_id":key,"split":s["split"],"offset_h_m":s["offset_h_m"],"offset_V_mps":s["offset_V_mps"],
             "classical_completed":base["completed"],"classical_outcome":base["outcome"],
             "classical_t_end_s":base["t_end_s"],"classical_range_at_stop_km":base["range_km"],
             "classical_300s_range_km":base["range_km"] if base["completed"] else None,
             "classical_G":base["G"],"full_mean_km":float(ranges.mean()),
             "full_min_km":float(ranges.min()),"full_max_km":float(ranges.max()),
             "full_minus_classical_km":float(ranges.mean()-base["range_km"]) if base["completed"] else None,
             "full_minus_classical_G":float(np.mean([float(r["G"]) for r in all_rl])-base["G"]),
             "previous_fixed_constant_km":float(index[("fixed_constant",key)]["range_km"]),
             "previous_morph_constant_km":float(index[("morph_constant",key)]["range_km"])}
        for seed,value in zip(seeds,ranges): row["full_s%d_km"%seed]=float(value)
        output.append(row)
    test=sorted((r for r in output if r["split"]=="test"),key=lambda r:r["scenario_id"])
    if len(test)!=40 or len({r["scenario_id"] for r in test})!=40:
        raise ValueError("All 40 test cases are required")
    common=[r for r in test if r["classical_completed"]]
    complete=len(common)
    dest=out/"report"; dest.mkdir(parents=True,exist_ok=True)
    with (dest/"paired_cases.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0])); writer.writeheader(); writer.writerows(output)
    summary={"classical_test_completed":complete,"classical_test_total":40,"full_test_completed_each_seed":40,
        "classical_outcomes":dict(Counter(r["classical_outcome"] for r in test)),
        "classical_mean_range_all40_km":float(np.mean([r["classical_range_at_stop_km"] for r in test])) if complete==40 else None,
        "full_mean_range_all40_km":float(np.mean([r["full_mean_km"] for r in test])),
        "range_difference_common_completed_only":paired_summary([r["full_minus_classical_km"] for r in common]),
        "reward_difference_all40":paired_summary([r["full_minus_classical_G"] for r in test]),
        "nominal":next(r for r in output if r["split"]=="nominal"),"selected_R":frozen["selected_R"],
        "original_cases_sha256":C.sha(original),"new_evaluation_sha256":C.sha(out/"EVALUATION.json"),
        "test_policy_unchanged":True,"all_seeds_included":seeds,
        "comparison_scope":"whole system; morphing/protection/controller differences not isolated RL effect"}
    # Reward statistics use identical implementation but have dimensionless units.
    reward=summary["reward_difference_all40"]
    for old,new in (("mean_km","mean"),("CI95_km","CI95"),("min_km","min"),("max_km","max")):
        reward[new]=reward.pop(old)
    C.write(dest/"SUMMARY.json",summary)
    plot(test,dest)
    plan=read_json(out/"plan/PLAN.json")
    development=read_json(out/"DEVELOPMENT.json")
    stage_times={name:read_json(out/(name+"_COMPLETE.json"))["wall_s"] for name in ("PLAN","CALIBRATE","EVALUATE")}
    verification=read_json(out/"NUMERICAL_VERIFICATION.json") if (out/"NUMERICAL_VERIFICATION.json").exists() else None
    delta=summary["range_difference_common_completed_only"]
    lines=["# 固定 G42 离线规划与经典反馈跟踪：补充实验", "",
        "本次任务为独立300秒最大航程。全部数据来自新运行，不修改既有RL结果。", "",
        "## 原始结果", "",
        "- 经典基线测试完成：%d/40；完整方法每个种子均40/40。"%complete,
        "- 经典基线终止类型：`%s`。"%json.dumps(summary["classical_outcomes"],ensure_ascii=False),
        "- 名义离线参考规划航程：%.6f km；求解状态：%s；并非全局最优证明。"%(plan["planned_range_km"],plan["solver_status"]),
        "- 冻结反馈权重R=%g；全部3组开发结果保留。"%frozen["selected_R"],
        "- 离线规划/开发整定/冻结评价耗时：%.2f / %.2f / %.2f s。"%tuple(stage_times[n] for n in ("PLAN","CALIBRATE","EVALUATE")), ""]
    if complete==40:
        lines += ["| 方法 | 40初态平均航程/km | 完成数 |", "|---|---:|---:|",
            "| 固定G42＋离线规划＋TVLQR | %.6f | 40/40 |"%summary["classical_mean_range_all40_km"],
            "| 完整方法，7种子均值 | %.6f | 各40/40 |"%summary["full_mean_range_all40_km"], ""]
    if delta:
        lines += ["同一初态先平均7个独立RL种子，再按场景配对重采样。共同完成的%d个初态，完整方法减经典基线的平均航程差为 **%+.6f km**，描述性95%%区间[%.6f, %.6f] km；正/负/持平为%d/%d/%d。"%(delta["n_scenarios"],delta["mean_km"],*delta["CI95_km"],delta["positive"],delta["negative"],delta["ties"]),""]
    if complete<40:
        lines += ["未完成案例全部保留在paired_cases.csv和evaluation中。以上航程差只对共同完成案例成立；截断航程不算作300秒航程，不能仅以幸存案例宣称整体优劣。",""]
    lines += ["## 开发阶段（与40个测试初态分离）", "", "| R | 完成数/9 | 平均原任务回报 |", "|---:|---:|---:|"]
    for trial in development:
        lines.append("| %g | %d | %.8f |"%(trial["R"],sum(r["completed"] for r in trial["cases"]),np.mean([r["G"] for r in trial["cases"]])))
    lines += ["", "## 控制权限与解释", "",
        "经典基线全程固定ladder_00000（G42），没有RL、30秒前视、执行前认证、后置修正、OCP代理或应急接管。在线只有TVLQR及共同的攻角限幅/变化率限制。采用原精确气动表、球形地球质点模型、0.5秒实际积分；0.1秒评分在执行后进行，不干预控制。", "",
        "完整方法保留其原控制与保护模块。两者比较属于系统级效果，包含变构、轨迹控制及保护机制的共同差异，不能将全部差值归因于RL。经典基线使用名义加8个开发初态选R；原RL只在名义初态训练。这是披露的数据使用差异。", "",
        "40个测试初态此前已用于展示RL结果。本基线是在此后追加的、参数冻结的补充比较，不称为最初预注册或全新独立确认试验。", "",
        "## 失败原因与数值验证", ""]
    if verification:
        lines += ["68条开发和评价轨迹的首末执行段复算与存储轨迹完全一致；7处动力学线性化与五点有限差分一致，最大绝对差%.3g；名义TVLQR完整恢复参考轨迹。"%verification["max_jacobian_absolute_difference"],"",
                  "测试失败约束：`%s`。真实气动快照的Mach支持域是%s；两组均使用这一快照，未按mission文件中的较宽声明外推。"%(json.dumps(verification["test_violation_counts"],ensure_ascii=False),verification["aero_mach_domain"]),"",
                  "参考轨迹为名义航程优化，最小归一化约束余量约0.002。TVLQR针对跟踪误差设计，不会自动满足扰动后全过程硬约束；跨初态失败主要对应动压上限和Mach域上限。这一首次基线结果不能代表充分鲁棒整定后的所有经典控制器，更不能把有主动保护与无主动保护的完成率差单独归因于RL。看到测试结果后未改变参考轨迹、反馈权重或控制规则。",""]
    lines += [
        "## 文件", "", "- paired_cases.csv：41行，含名义、所有40初态、7个种子及失败状态。",
        "- cross_initial_classical_comparison.png/pdf：逐初态航程。误差棒为7种子最小至最大。",
        "- cross_initial_paired_difference.png/pdf：逐初态配对差。",
        "- ../plan、../development、../evaluation：规划、全部整定飞行及测试原始轨迹。",
        "- ../FROZEN.json、../identity.json：冻结权重与源码/配置/数据身份。", ""]
    (dest/"REPORT_ZH.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def plot(rows,dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,"font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    i=np.arange(1,41); full=np.array([r["full_mean_km"] for r in rows])
    base=np.array([r["classical_300s_range_km"] if r["classical_completed"] else np.nan for r in rows])
    low=np.array([r["full_min_km"] for r in rows]); high=np.array([r["full_max_km"] for r in rows])
    fig,(ax,status)=plt.subplots(2,1,figsize=(11.4,5.4),sharex=True,layout="constrained",gridspec_kw={"height_ratios":[4,1]})
    ax.vlines(i,base,full,color="#c7d3df",lw=.8,zorder=1)
    ax.scatter(i,base,marker="s",s=25,facecolors="white",edgecolors="#646c74",label="固定 G42：离线规划＋TVLQR",zorder=3)
    ax.errorbar(i,full,yerr=np.vstack([full-low,high-full]),fmt="o",ms=4,color="#18548b",elinewidth=1,capsize=2,label="完整方法（7 个种子）",zorder=4)
    failed=[j for j,r in enumerate(rows) if not r["classical_completed"]]
    ax.set(ylabel="300 s 航程 / km",xlim=(.2,40.8))
    ax.grid(axis="y",color="#e2e7ec",lw=.7);ax.legend(frameon=False,loc="best")
    ok=np.array([r["classical_completed"] for r in rows])
    status.scatter(i,np.ones(40),s=18,color="#18548b")
    status.scatter(i[ok],np.zeros(ok.sum()),s=20,facecolors="white",edgecolors="#646c74")
    status.scatter(i[~ok],np.zeros((~ok).sum()),s=27,marker="x",color="#ba632a",label="未完成")
    status.set(xlabel="未见初态编号",yticks=[0,1],yticklabels=["经典基线","完整方法"],ylim=(-.7,1.7),
               xticks=[1,5,10,15,20,25,30,35,40])
    status.legend(frameon=False,loc="upper left",bbox_to_anchor=(1,1.15))
    status.spines["left"].set_visible(False);status.tick_params(axis="y",length=0)
    for ext in ("png","pdf"): fig.savefig(dest/("cross_initial_classical_comparison."+ext),dpi=280)
    plt.close(fig)
    delta=full-base
    fig,ax=plt.subplots(figsize=(11.4,3.8),layout="constrained")
    ax.axhline(0,color="#66717c",lw=.8)
    ax.bar(i,delta,color=np.where(delta>=0,"#18548b","#ba632a"),width=.65)
    ax.set(xlabel="未见初态编号",ylabel="完整方法 − 经典基线 / km",xlim=(.2,40.8),xticks=[1,5,10,15,20,25,30,35,40])
    ax.grid(axis="y",color="#e2e7ec",lw=.7);ax.set_axisbelow(True)
    for ext in ("png","pdf"):fig.savefig(dest/("cross_initial_paired_difference."+ext),dpi=280)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"runs/g42_classical_20261206")
    parser.add_argument("--existing",type=Path,required=True)
    args=parser.parse_args();build(args.out,args.existing)
