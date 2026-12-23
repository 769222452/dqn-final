"""Offline, matched Center17 analysis. Reads final prediction files only, never runs the simulator."""
import csv
import io
import os
from collections import Counter
from pathlib import Path
from statistics import mean

from ars17.engine import ids, CASES, load, check, c, file_sha256, digest, np, equivalent
from ars17 import verify_pairs as audit
from ars17.evaluate import paired, differences, miss_reason, NREP, SPEC

OLD = Path(os.environ["ARS17_ROOT"]).resolve()
ROOT = Path(os.environ["P0S17_ROOT"]).resolve()
OUT = ROOT / "review"
PANELS = ("fit", "hold", "dev")
ROLES = ("base", "open", "feedback", "final")
LABEL = dict(base="原 ARS", open="仅改开局", feedback="仅改修正", final="联合策略",
             fit="拟合", hold="内部验证", dev="开发")
HARD = {45314000+i for i in (3,10,30,67,70,78,104,111,113)}
STAGES = ((0,408),(408,804),(804,1200))
TIMES = (48,240,408,600,804,1200)


def csv_out(name, rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    c.atom(OUT / (name+".csv"), buf.getvalue().encode("utf-8-sig"))


def read_new(role, k, policy):
    p = ROOT/"flights"/role/f"{k}.json.gz"
    z = load(p)
    d = z["data"]
    r = d["row"]
    check(z["case"] == CASES[k] and r["case_id"] == CASES[k]["case_id"] and
          r["seed"] == k and r["scenario_id"] == CASES[k]["scenario_id"] and
          r["controller"]["morph"] is True and not d["labels"], f"binding {p}")
    audit.requests(d, policy, c.CFG["actions"])
    audit.execution(d)
    audit.outcome(d, CASES[k]["target"])
    return d, file_sha256(p)


def average(xs):
    v = [x for x in xs if x is not None]
    return mean(v) if v else None


def snapshot(d, role, split, h):
    r = d["row"]
    v = {s:r[s] for s in ("case_id","seed","target_range_km","target_speed_mps","hit","G","dD_km",
         "dV_mps","failure_category","failed","physical_violation","t_end","min_margin","n_switches",
         "protect_fraction","wall_s")}
    trace={int(item[0]):item[-1]for item in d.get("trace",[])}
    v.update(role=role, split=split, miss_reason=miss_reason(r), sha256=h,context=d.get("context"),
             event_0=trace.get(0),event_384=trace.get(384),
             first_w=d["requests"][0]["requested_w"], first_cl_delta=d["requests"][0]["delta_cl"])
    for j,(lo,hi) in enumerate(STAGES,1):
        req = d["requests"][lo//12:hi//12]
        exe = [e for e in d["execution"][lo//3:hi//3] if e["committed"]]
        v[f"requests{j}"] = len(req)
        v[f"commits{j}"] = len(exe)
        v[f"w{j}"] = average(u["requested_w"] for u in req)
        v[f"CL{j}"] = average(e["certified_cl"] for e in exe)
    return v


def contrast(x, y):
    a, b = x["row"], y["row"]
    v = dict(seed=a["seed"], split=CASES[a["seed"]]["split"], delta_hit=int(b["hit"])-int(a["hit"]),
             delta_G=b["G"]-a["G"], **differences(x,y))
    v["initial_plan_changed"] = int(x["plans"][0] != y["plans"][0])
    v["request_pairs"] = min(len(d["requests"]) for d in (x,y))
    for key in ("continuous_w","requested_w","delta_cl"):
        v["changed_"+key] = sum(r[key]!=s[key] for r,s in zip(x["requests"], y["requests"]))
    committed = [(r,s) for r,s in zip(x["execution"],y["execution"]) if r["committed"] and s["committed"]]
    v["execution_pairs"] = len(committed)
    v["changed_geometry"] = sum((r["source"],r["target"])!=(s["source"],s["target"]) for r,s in committed)
    v["changed_certified_cl"] = sum(r["certified_cl"]!=s["certified_cl"] for r,s in committed)
    for t in TIMES:
        i=t//3-1
        both = all(len(d["steps"])>i and d["execution"][i]["committed"] and d["steps"][i][1]==t for d in (x,y))
        for key,j,scale in (("km",5,1000),("mps",3,1),("height_m",2,1)):
            v[f"diff_{key}_{t}"] = (y["steps"][i][j]-x["steps"][i][j])/scale if both else None
    return v


def interaction(records, index):
    d = np.asarray([[r["hit_interaction"],r["G_interaction"]] for r in records])
    rng = np.random.default_rng([SPEC["bootstrap_seed"],index])
    ci = np.quantile(d[rng.integers(0,len(d),(NREP,len(d)))].mean(axis=1), [.025,.975],axis=0)
    return dict(hit=d[:,0].mean().item(), hit_ci=ci[:,0].tolist(), reward=d[:,1].mean().item(),
                reward_ci=ci[:,1].tolist(), only_combined=sum(r["pattern"]=="0001" for r in records),
                lost_combined=sum(r["pattern"]=="1110" for r in records), patterns=dict(Counter(r["pattern"] for r in records)))


def aggregate(rows):
    z = c.summary(rows)
    z["reasons"] = dict(Counter(miss_reason(r) for r in rows if not r["hit"]))
    z["physical"] = sum(r["physical_violation"] for r in rows)
    z["failed"] = sum(r["failed"] for r in rows)
    z["phase"] = [{field:average(r[field+str(j)] for r in rows) for field in ("w","CL")} |
                  {"cases_w":sum(r[f"w{j}"] is not None for r in rows),"cases_CL":sum(r[f"CL{j}"] is not None for r in rows)}
                  for j in (1,2,3)]
    return z


def analyze():
    check(OLD != ROOT and OLD not in ROOT.parents and ROOT not in OLD.parents,"use separate output folders")
    cohort,cfg = audit.setup(OLD)
    policy = load(OLD/"policies/final.json")
    parent,_ = audit.model_check(policy, load(OLD/"search_design.json"),load(OLD/"frozen.json"))
    check(cfg==c.CFG and all([CASES[k]for k in ids(s)]==cohort[s]for s in PANELS),"cohort or configuration")
    platform = load(OLD/"platform.json")
    key = digest(platform)
    smoke = sorted(int(p.name.split(".")[0]) for p in (ROOT/"flights/reload").glob("*.json.gz"))
    check(len(smoke)==len(set(smoke))==3 and set(smoke)<=set(ids("fit")), "reload ids")
    for role in ROLES:
        want = CASES.keys() if role in ("base","final") else ids("hold")+ids("dev")
        check({p.name for p in (ROOT/"flights"/role).glob("*.json.gz")}=={f"{k}.json.gz" for k in want},role+" inventory")
    report = dict(old_job=platform["slurm"],old_policy=policy["sha256"],reload_seeds=smoke,bootstrap=NREP,
                  bootstrap_seed=SPEC["bootstrap_seed"],panels={},cohort_sha256=digest(cohort))
    records=[]; drift=[]; changes=[]; failed19=[]; factor=[]
    for i,split in enumerate(PANELS):
        roles = ("base","final") if split=="fit" else ROLES
        rows = {role:[] for role in roles}
        for k in ids(split):
            prev,_ = audit.flight(OLD,"final",CASES[k],policy,cfg,key)
            orig = audit.flight(OLD,"v15",CASES[k],parent,cfg,key)[0] if split=="dev" else None
            bundle = {}
            for role in roles:
                d,h = read_new(role,k,policy)
                bundle[role] = d
                summary = snapshot(d,role,split,h)
                rows[role].append(dict(d["row"], **summary))
                records.append(summary)
            b = bundle["base"]
            if k in smoke:
                equivalent(bundle["final"], read_new("reload",k,policy)[0])
            source = contrast(prev,b)
            source["same_class"] = prev["row"]["failure_category"]==b["row"]["failure_category"]
            source["same_plans"] = prev["plans"]==b["plans"]
            source["same_execution"] = prev["execution"]==b["execution"]
            source["same_requests"] = prev["requests"]==b["requests"]
            drift.append(source)
            for role in roles[1:]:
                changes.append(dict(role=role,**contrast(b,bundle[role])))
            if split=="fit":
                continue
            item = dict(seed=k,split=split,pattern="".join(str(int(bundle[r]["row"]["hit"])) for r in roles))
            for f in ("hit","G"):
                a,u,v,z = [bundle[m]["row"][f] for m in roles]
                item[f+"_interaction"] = z-u-v+a
            factor.append(item)
            if split=="dev" and not prev["row"]["hit"]:
                line = dict(seed=k,short_v15=orig["row"]["dD_km"]< -10,v15_dD_km=orig["row"]["dD_km"],
                            target_range_km=b["row"]["target_range_km"],target_speed_mps=b["row"]["target_speed_mps"])
                for label,d in [("old",prev),*bundle.items()]:
                    for f in ("hit","G","dD_km","dV_mps","failure_category","min_margin","t_end"):
                        line[label+"_"+f] = d["row"][f]
                failed19.append(line)
        comparison = {}
        for j,(a,m) in enumerate([("base","final")] if split=="fit" else
                     [("base","final"),("base","open"),("base","feedback"),("open","final"),("feedback","final")]):
            comparison[m+"-"+a] = paired(rows[a],rows[m],710+10*i+j)
        part = dict(methods={role:aggregate(rows[role])for role in roles},pairs=comparison)
        if split!="fit":
            part["interaction"] = interaction([r for r in factor if r["split"]==split],810+i)
        report["panels"][split]=part
    hard=[r for r in failed19 if r["short_v15"]]
    check(len(failed19)==19 and {r["seed"]for r in hard}==HARD,"historical diagnostic groups")
    report["baseline_matches"] = {f:sum(r[f]for r in drift)for f in
                                    ("same_class","same_plans","same_requests","same_execution","same_path")}
    report["old19_hits"] = [r["seed"] for r in failed19 if r["final_hit"]]
    report["old9_hits"] = [r["seed"] for r in hard if r["final_hit"]]
    csv_out("逐例结果",records)
    csv_out("旧ARS复现",drift)
    csv_out("相对基线变化",changes)
    csv_out("逐例交互",factor)
    csv_out("原19例未命中",failed19)
    csv_out("原9例短缺",hard)
    c.atom(OUT/"统计.json",c.encode(report))
    return report,changes,hard

def f(v, digits=2):
    return "—" if v is None else f"{v:.{digits}f}"


def interval(ci,scale=1):
    return "["+", ".join(f(x*scale,2 if scale==100 else 3) for x in ci)+"]"


def text_report(q,changes,hard):
    panels=q["panels"]
    dev=panels["dev"]
    z=dev["methods"]["final"]
    p=dev["pairs"]["final-base"]
    n=z["hit"]
    benchmark=q["baseline_matches"]
    match=all(v==280 for v in benchmark.values())
    lines=["# Center17 单种子闭环复核","",
           f"联合策略在原开发集命中 **{n}/120（{n/1.2:.2f}%）**。按严格超过 90% 的口径，"
           +("已达到至少 109 例的开发集目标。" if n>=109 else f"还需净增 {109-n} 例。")
           +f"相对同期重放的原 ARS，救回 {p['gained']} 例、损失 {p['lost']} 例。完整飞完 {z['completed']} 例，真实越限 {z['physical']} 例。","",
           f"种子 17。各任务沿用已冻结的目标与 L2 扰动，1200 s 航程误差不超过 5 km、末速误差不超过 25 m/s 且正常完成才算命中。"
           "内部验证和开发场景均有历史使用记录，以下结果只反映本次配对回归表现，不能估计训练种子间的波动或代替独立测试。","",
           "## 各组完整分母","",
           "|场景组|方法|命中|平均回报|航程 MAE / km|末速 MAE / (m/s)|中断|真实越限|",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s,a in panels.items():
        for role,x in a["methods"].items():
            lines.append(f"|{LABEL[s]}|{LABEL[role]}|{x['hit']}/{x['n']}|{x['mean_G']:.4f}|"
                         f"{f(x['range_mae_completed_km'])}|{f(x['speed_mae_completed_mps'])}|{x['failed']}|{x['physical']}|")
    lines+=["","平均绝对误差只按正常飞完的任务计算，命中率和平均回报包含所有任务。真实越限计入中断。","",
            "## 按场景配对","",
            "|场景组|比较|救回 / 损失|命中差及 95% 区间（百分点）|回报差及 95% 区间|新增中断 / 越限|",
            "|---|---|---:|---:|---:|---:|"]
    for s,a in panels.items():
        for key,d in a["pairs"].items():
            b,c0=key.split("-")
            lines.append(f"|{LABEL[s]}|{LABEL[b]} 减 {LABEL[c0]}|{d['gained']} / {d['lost']}|"
                         f"{100*d['hit_delta']:+.2f} {interval(d['hit_delta_ci95'],100)}|"
                         f"{d['mean_delta_G']:+.3f} {interval(d['mean_delta_G_ci95'])}|"
                         f"{len(d['new_failures'])} / {len(d['new_violations'])}|")
    lines+=["",f"每次按完整任务成对重采样 {NREP:,} 次，报告百分位区间，未做多重比较校正。"
            f"开发集联合策略相对基线的双侧精确 McNemar 检验 p = {p['mcnemar_exact_two_sided']:.4g}。","",
            "### 开局和反馈的交互","",
            "交互按逐例的联合策略减仅改开局、减仅改修正、再加原 ARS 计算。正值表示联合收益高于两个单独收益之和。"
            "只在完整配对上比较，同一命中任务不能重复计数。",""]
    for s in ("hold","dev"):
        a=panels[s]["interaction"]
        lines.append(f"- {LABEL[s]}的命中交互为 {a['hit']*100:+.2f} 个百分点 {interval(a['hit_ci'],100)}，"
                     f"回报交互为 {a['reward']:+.3f} {interval(a['reward_ci'])}。"
                     f"仅联合策略命中 {a['only_combined']} 例，只有联合策略未命中 {a['lost_combined']} 例。")
    lines+=["","## 开发集指令与执行","",
            "|方法|首计划有变化的案例|连续 w 改变|离散 w 改变|升力增量改变|实际构型序列改变步数|认证升力改变步数|",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for m in ROLES[1:]:
        x=[a for a in changes if a["split"]=="dev" and a["role"]==m]
        sums=lambda k:sum(r[k]for r in x)
        vals=[str(sums(k))+"/"+str(sums("request_pairs" if i<3 else "execution_pairs")) for i,k in
              enumerate(("changed_continuous_w","changed_requested_w","changed_delta_cl","changed_geometry","changed_certified_cl"))]
        lines.append(f"|{LABEL[m]}|{sums('initial_plan_changed')}/120|"+"|".join(vals)+"|")
    lines+=["","分子为相对原 ARS 的差异次数，分母分别为共同发出的 12 s 请求数与双方都提交的 3 s 执行步数。","",
            "|方法|前段 w / 认证 CL|中段 w / 认证 CL|后段 w / 认证 CL|",
            "|---|---:|---:|---:|"]
    for m,x in dev["methods"].items():
        lines.append(f"|{LABEL[m]}|"+"|".join(f"{f(t['w'],3)} / {f(t['CL'],4)}"for t in x["phase"])+"|")
    lines+=["","以 408 s 和 804 s 两次跨阶段首条指令分期。先在每条轨迹中取均值，再对有记录的案例等权平均。"
            "请求档位和实际构型编号分开统计。","",
            "### 联合策略减原 ARS 的航程和速度差","",
            "|组别|时刻 / s|共同有数据例数 / 组内总数|航程差 / km|速度差 / (m/s)|",
            "|---|---:|---:|---:|---:|"]
    for grp,op in (("全部",None),("救回",1),("损失",-1)):
        x=[r for r in changes if r["role"]=="final" and r["split"]=="dev" and (op is None or r["delta_hit"]==op)]
        if not x:
            continue
        for t in TIMES:
            dist=[r[f"diff_km_{t}"]for r in x if r[f"diff_km_{t}"]is not None]
            lines.append(f"|{grp}|{t}|{len(dist)}/{len(x)}|{f(average(dist))}|{f(average(r[f'diff_mps_{t}']for r in x))}|")
    lines+=["","仅比较双方均执行到该时刻的记录，救回和损失组按结果事后划分。","",
            "## 失败分类与原困难任务","",
            "开发集联合策略未命中分类如下。RANGE、SPEED、BOTH 分别表示飞完后仅航程不符、仅末速不符、两项均不符。其余类别表示中断。","",
            "、".join(f"{k} {v} 例"for k,v in sorted(z["reasons"].items())) or "未出现失败。","",
            f"历史 ARS 未命中的 19 例中，本次联合策略命中 {len(q['old19_hits'])} 例。"
            f"按历史 v15 航程误差小于 −10 km 锁定的 9 例中命中 {len(q['old9_hits'])} 例。"
            "下表按场景种子末三位编号，误差为实际减目标。中断轨迹不填终点误差。","",
            "|编号|原 ARS 航程误差 / km|联合航程误差 / km|联合末速误差 / (m/s)|结果|",
            "|---|---:|---:|---:|---|"]
    for r in hard:
        complete=r["final_failure_category"] in ("COMPLETED_HIT","COMPLETED_MISS")
        lines.append(f"|{r['seed']%1000:03}|{r['old_dD_km']:.3f}|"
                     f"{f(r['final_dD_km'] if complete else None,3)}|{f(r['final_dV_mps'] if complete else None)}|"
                     f"{r['final_failure_category']}|")
    lines+=["","## 复现检查","",
            f"历史作业 {q['old_job']}。280 个基线任务中，结果分类相同 {benchmark['same_class']} 例，"
            f"计划相同 {benchmark['same_plans']} 例，请求相同 {benchmark['same_requests']} 例，"
            f"认证执行相同 {benchmark['same_execution']} 例，逐步记录相同 {benchmark['same_path']} 例。"
            +("基线复现一致。" if match else "基线存在差异，须先核对旧ARS复现.csv，所有配对采用同期重放。"),
            "另有 3 个拟合案例加载冻结策略后重放，计划、请求、执行、逐步记录和关键结果均逐值相同。","",
            "逐例结果.csv 保留全体方法，原19例未命中.csv 与原9例短缺.csv 是历史分组子表。"
            "逐例交互.csv 的四位编码顺序为原 ARS、仅改开局、仅改修正、联合策略，1 为命中。"
            "相对基线变化.csv 给出首次变化、共同执行分母及各时刻差值。统计.json 包含逐组的交互、配对区间和新增失败编号。"]
    c.atom(OUT/"配对复核.md",("\n".join(lines)+"\n").encode("utf-8"))
    print("POST",n,120,p["gained"],p["lost"],"matched prior",match,"output",OUT)


if __name__=="__main__":
    text_report(*analyze())