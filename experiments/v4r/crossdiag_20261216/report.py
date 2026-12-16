"""Render the reviewed ledger in Chinese using only local assets."""
import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from .figures import draw, read_rows

CATEGORIES = [
    ("COMPLETED_HIT","命中"),("COMPLETED_MISS","正常飞完未命中"),
    ("CERTIFICATION_REJECTED","认证拒绝"),("PHYSICAL_CONSTRAINT_VIOLATION","物理越限"),
    ("AERODYNAMIC_MODEL_DOMAIN_EXIT","模型域退出"),("EXECUTION_REJECTED","执行拒绝")]
NAMES=dict(SS="学生全程",TS="教师开局，学生续接",ST="学生开局，教师续接",TT="教师全程")


def fmt(x,nd=3):
    return "未测" if x is None else f"{x:.{nd}f}"


def interval(x):
    return "未测" if x is None else f"[{x[0]:+.3f}, {x[1]:+.3f}]"


def percent(x):
    return "未测" if x is None else f"{x*100:.1f}%"


def result_row(name,d):
    return [name,d["n"],f'{d["hits"]} ({percent(d["rate"])})',fmt(d["G"]),
            *[d["outcomes"].get(k,0) for k,_ in CATEGORIES[1:]]]


def contrast(name,x):
    return [name,x["n"],x["rescue"],x["loss"],
            f'{x["positive"]} / {x["zero"]} / {x["negative"]}',fmt(x["gain"]),interval(x["gain_ci"])]


class Report:
    def __init__(self):
        self.md=[]
        self.html=[]

    def title(self,s,level=2):
        self.md.append("#"*level+" "+s)
        self.html.append(f"<h{level}>{escape(s)}</h{level}>")

    def p(self,s,key=False):
        self.md.append(("**"+s+"**") if key else s)
        attr=' class="note"' if key else ''
        self.html.append(f"<p{attr}>{escape(s)}</p>")

    def table(self,header,rows):
        def md(x):
            return "| "+" | ".join(str(t) for t in x)+" |"
        def tr(row,tag="td"):
            return "<tr>"+"".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in row)+"</tr>"
        self.md.append("\n".join([md(header),md(["---"]*len(header)),*[md(r) for r in rows]]))
        self.html.append("<div class='scroll'><table><thead>"+tr(header,"th")+"</thead><tbody>"+
                         "".join(tr(r) for r in rows)+"</tbody></table></div>")

    def fig(self,root,key,alt):
        import base64
        self.md.append(f"![{alt}]({key}.png)")
        blob=base64.b64encode((root/(key+".svg")).read_bytes()).decode()
        self.html.append(f'<img alt="{alt}" src="data:image/svg+xml;base64,{blob}">')

    def write(self,root,d,cross,panel):
        from .viewer import page
        (root/"report_ZH.md").write_text("\n\n".join(self.md)+"\n",encoding="utf8")
        (root/"report_ZH.html").write_text(page("\n".join(self.html),d,cross,panel),encoding="utf8")


def report(root,redraw=True):
    if redraw:
        draw(root)
    d=json.loads((root/"diagnostic.json").read_bytes())
    cross=read_rows(root/"crossed_64.csv")
    panel=read_rows(root/"paired_32.csv")
    a=d["grid"]
    p=d["panel"]
    l=d["labels"]
    h=d["cohorts"]
    allx=a["all"]
    diff=allx["TT_minus_SS"]
    full=p["all"]
    hard=p["hard14"]
    info=l["all"]
    u=h["hard128"]
    r=Report()
    r.title("任务难度、教师建议与学生执行",1)
    r.p(f'冻结种子 17 的 v9 学生与同一教师，完成 {d["flights"]} 次新评价。'
        '其中 128 次用于任务和扰动交叉，64 次用于历史 32 例的续接对照。原始训练面板为 800 例。'
        '这些分母分别报告，不能相加计算总体成绩。')
    r.p(f'新交叉面板中，学生命中 {allx["SS"]["hits"]}/64，教师命中 {allx["TT"]["hits"]}/64。'
        f'在原学生未命中的组合中，教师命中 {diff["rescue"]} 个。反过来有 {diff["loss"]} 个组合仅学生命中。'
        f'两者共同命中 {allx["SS"]["hits"]-diff["loss"]} 个，两者均未命中 {64-allx["SS"]["hits"]-diff["rescue"]} 个。',True)
    r.p(f'历史 128 个困难案例中，只有 14 例有完整四种策略顺序对照。'
        f'在这 14 例中，至少一种顺序命中的有 {sum(any(q[k+"_hit"]=="True" for k in NAMES) for q in panel if q["hard"]=="True")} 例。'
        f'其余 114 例未做这轮续接配对。既有 R0 教师在 128 例中命中 {u["r0_teacher"].get("COMPLETED_HIT",0)} 例。')
    r.title("一　同一任务遇到不同扰动，会不会从命中变成失败")
    r.p("按原先的分层规则，F 表示落在历史固定构型经验凸包内，M 表示落在历史变构经验凸包内且在固定凸包外。"
        "两种策略在两层均允许变构。F、M 描述采样位置，不能用来证明物理可达性或变构的独立贡献。")
    dist=d["distribution"]
    r.p(f'原训练集有 {dist["distinct_targets"]} 个不同的目标坐标和 {dist["distinct_scenarios"]} 个扰动场景。'
        '每个场景对应 F、M 各一个不同目标。每个目标仅配一个场景，难以从原记录判断换一个场景会怎样。'
        f'按原 20 km × 20 m/s 网格计，F、M 层各 400 个点，分别占用 {dist["grid_cells"]["F"]["occupied_cells"]} 和 '
        f'{dist["grid_cells"]["M"]["occupied_cells"]} 个网格，两层采样密度有明显差异。')
    r.fig(root,"target_coverage","原始终点与采样目标分布")
    r.p("已用原始 216 条扫描记录重算两组凸包，全部顶点与仓库一致。固定构型 36 次中 28 次飞完、8 次认证拒绝。"
        "允许变构 180 次中 58 次飞完、122 次认证拒绝。两组计划集合和样本数不同，旧扫描的飞完比例不能用来比较两种构型权限。")
    r.p(f'按航程相差不超过 5 km 且末速相差不超过 25 m/s 查找旧扫描终点，'
        f'800 个训练目标中有 {dist["fixed_proximity"]} 个靠近固定终点、{dist["morph_proximity"]} 个靠近变构终点，'
        f'去重后覆盖 {dist["any_proximity"]} 个。另 {800-dist["any_proximity"]} 个目标没有这种近邻。'
        "这里只比较坐标，未要求扰动相同。缺少旧扫描近邻不代表无法命中，有近邻也不保证新场景命中。")
    r.fig(root,"crossed_grid","8 个目标与 8 个扰动场景的交叉结果")
    r.p("每行固定航程和末速目标，每列共用同一个完整扰动场景。E1 至 E8 对应 L2 场景种子 16121640 至 16121647。"
        "场景还包括初始状态变化，因此场景差异包含初态和沿途扰动两方面。")
    header=["层别和方法","例数","命中","平均回报",*[s for _,s in CATEGORIES[1:]]]
    r.table(header,[result_row(("全部" if g=="all" else g)+" · "+NAMES[k],a[g][k])
                    for g in ("all","F","M") for k in ("SS","TT")])
    r.p(f'教师减学生的配对命中率差为 {100*diff["rate_change"]:+.2f} 个百分点，'
        f'双向重采样 95% 区间为 [{100*diff["rate_ci"][0]:+.2f}, {100*diff["rate_ci"][1]:+.2f}] 个百分点。'
        f'平均回报差为 {diff["gain"]:+.3f}，区间 {interval(diff["gain_ci"])}。')
    completed=allx["completed_together"]
    loss=allx["students_only"]
    r.p(f'仅学生命中的 {diff["loss"]} 个组合里，教师有 {loss.get("CERTIFICATION_REJECTED",0)} 次认证拒绝、'
        f'{loss.get("PHYSICAL_CONSTRAINT_VIOLATION",0)} 次真实约束越限、{loss.get("COMPLETED_MISS",0)} 次飞完未命中。'
        f'在双方都正常飞完的 {completed["SS"]["n"]} 个组合里，学生命中 {completed["SS"]["hits"]} 个，'
        f'教师命中 {completed["TT"]["hits"]} 个。这个子集取决于执行结果，仅用于解释差距，正式分母仍是 64。',True)
    teacher_only=[q for q in cross if q["TT_hit"]=="True" and q["SS_hit"]=="False"]
    if len(teacher_only)==1:
        row=teacher_only[0]
        r.p(f'仅教师命中的组合为 {row["target"][-2:]} × E{int(row["environment"])-16121639}。'
            f'学生在该组的航程偏差为 {float(row["SS_dD_km"]):+.3f} km，'
            f'末速偏差为 {float(row["SS_dV_mps"]):+.3f} m/s。'
            '同一个目标在其他场景中的命中不能替代这一组的失败。')
    r.title("目标、扰动场景和组合效应",3)
    rows=[]
    for name,metric in [("命中","hit"),("回报","G")]:
        for k in ("SS","TT"):
            z=a[metric][k]["parts"]
            rows.append([NAMES[k]+" · "+name,*[percent(x) for x in (z["shares"] or [None]*3)]])
    r.table(["指标","目标主效应占比","场景主效应占比","组合与剩余波动"],rows)
    for k in ("SS","TT"):
        x=a["hit"][k]["parts"]
        r.p(f'{NAMES[k]}有 {x["mixed_targets"]}/8 个目标会随扰动改变命中结果，'
            f'有 {x["mixed_environments"]}/8 个扰动场景会随目标改变命中结果。')
    ss=a["hit"]["SS"]["values"]
    r.p(f'例如，学生在 M1 的 8 个场景中命中 {sum(ss[4]):.0f} 次，在 M2 命中 {sum(ss[5]):.0f} 次。'
        f'同一学生在 E3 场景命中 {sum(row[2] for row in ss):.0f} 个目标，在 E5 场景命中 {sum(row[4] for row in ss):.0f} 个。'
        "把所有 M 层目标统一归为不可完成，或把同一扰动下的所有任务归为相同难度，都会遗漏这些差异。")
    r.p("将单元值分别减去行均值和列均值，再加回全表均值，得到无法由两个主效应相加解释的剩余项。"
        "占比来自各项离差平方和。每个方法在每个组合只运行一次，剩余项还可能包括数值波动和墙钟超时，无法单独识别纯交互效应。"
        "只有 8 个目标和 8 个场景，估计描述本面板，不能当作总体方差贡献。")
    r.title("预先划分的三个留出区块",3)
    block=[("core","其余 6 个目标 × 6 个场景"),("target","只留目标 F4、M4"),
           ("environment","只留场景 E7、E8"),("both","目标和场景同时留出")]
    r.table(["区块","组合数","学生命中","教师命中","回报差（师减学）"],
            [[n,a["hit"]["SS"]["holdouts"][b]["n"],
              *[percent(a["hit"][k]["holdouts"][b]["mean"]) for k in ("SS","TT")],
              fmt(a["G"]["TT_minus_SS"]["holdouts"][b]["mean"])] for b,n in block])
    r.p("两种方法在这 64 个组合上均未重新拟合或调参。区块仅展示不同子集的表现。最小区块只有 4 个组合，不能据此作正式泛化结论。")
    r.title("二　保持同一个开局，更换续接策略")
    r.p("开局为前 48 秒。学→师表示先按学生的计划执行，到 48 秒时教师从学生实际保留的计划继续决策。"
        "师→学只替换开局，之后按新的状态由冻结学生重新决策。每次执行仍经过同一套认证和动力学。")
    r.fig(root,"paired_sequences","32 个训练案例的四种策略顺序")
    r.p(f'32 例均来自原拟合折，按历史早期表现分成四组，每组 8 例。'
        f'新跑的全程教师与 R0 逐步比较，{32-full["historical_tt_drift"]}/32 例在计划、请求、执行、状态及主要终点字段上一致。'
        f'四种顺序有 {full["interaction"]["n"]}/32 例满足开局和运行身份核对，有 {full["handoff_reached"]}/32 例实际进入教师续接。'
        "表中保留所有结局。成对归因只使用通过身份核对的记录。")
    r.table(header,[result_row(n+" · "+NAMES[k],group[k])
                    for n,group in [("32 例",full),("其中困难 14 例",hard)] for k in NAMES])
    pairs=[("替换开局，学生续接","TS_minus_SS"),("替换开局，教师续接","TT_minus_ST"),
           ("学生开局，教师续接","ST_minus_SS"),("教师开局，教师续接","TT_minus_TS"),
           ("全程教师对全程学生","TT_minus_SS")]
    for name,z in (("32 例",full),("困难 14 例",hard)):
        r.title(name+"的配对差异",3)
        r.table(["改动","可比","救回","丢失","回报升 / 平 / 降","平均回报差","95% 区间"],
                [contrast(x,z[k]) for x,k in pairs])
        ic=z["interaction"]
        r.p(f'以两种续接方式下的开局回报差作差，交互项均值为 {fmt(ic["mean"])}，区间 {interval(ic["ci"])}。'
            f'有 {ic["nonzero"]} 例的开局效果随续接方式变化，{ic["reversal"]} 例出现严格正负反转。'
            "同一案例下的两种干预没有累加。")
    difficult=[record for record in panel if record["hard"]=="True"]
    def errors(actor):
        ok=[q for q in difficult if q[actor+"_failure_category"]=="COMPLETED_MISS"]
        dmiss=[(abs(float(q[actor+"_dD_km"]))>5,abs(float(q[actor+"_dV_mps"]))>25) for q in ok]
        return [NAMES[actor],len(ok),dmiss.count((True,False)),dmiss.count((False,True)),
                dmiss.count((True,True)),len(difficult)-len(ok)-hard[actor]["hits"]]
    r.table(["困难 14 例","飞完未中","仅航程超差","仅末速超差","两项都超差","提前终止"],
            [errors(k) for k in NAMES])
    example=next(row for row in difficult if row["case"]=="ld_130043_F")
    r.p(f'同一开局建议的回报变化取决于谁负责后续决策。例如案例 130043 F，学生续接时把开局交给教师，回报变化为 {float(example["TS_minus_SS_G"]):+.3f}。'
        f'换为教师续接，同样的开局替换使回报变化 {float(example["TT_minus_ST_G"]):+.3f}。四条轨迹均未命中。回报变好与达到合格线是两个问题。')
    r.p("14 例来自在 R1 至 R9 均未命中且每轮有合格修正的 128 例，与历史抽样面板的交集。"
        f'128 例中，R0 教师有 {u["r0_teacher"].get("COMPLETED_MISS",0)} 例正常飞完未命中，'
        f'{u["r0_teacher"].get("CERTIFICATION_REJECTED",0)} 例认证拒绝，'
        f'{u["r0_teacher"].get("PHYSICAL_CONSTRAINT_VIOLATION",0)} 例物理越限。'
        "由于本组按学生的历史失败筛出，不能用它估计教师相对学生的总体优势。")
    r.title("三　合格建议有多少得到真实任务回报的验证")
    r.p(f'R9 的 800 例记录产生 {info["n"]:,} 条决策标签。'
        f'{info["eligible"]:,} 条满足原资格条件，其中 {info["measured"]} 条有单次替换的同状态配对证据，'
        f'占 {info["measured"]*100/info["eligible"]:.2f}%。另有 {info["eligible_untested"]:,} 条合格标签未评价实际收益。',True)
    def labelrow(k,n):
        v=l[k]
        return [n,v["n"],v["eligible"],fmt(v["error_mean"],4),v["measured"],v["different_execution"],
                " / ".join(str(v["gain_sign"].get(s,0)) for s in ("positive","zero","negative")),v["untested"]]
    r.table(["范围","全部","合格","模仿误差","有配对","执行改变","升 / 平 / 降","未评价"],
            [labelrow(k,n) for k,n in (("initial","开局"),("correction","后续"),
             ("qualified_changes","其中合格改变"),("clipped_corrections","其中裁剪过"),
             ("hard14_initial","困难 14 例开局"),("hard14_corrections","困难 14 例后续"))])
    r.p("模仿误差取学生计划与经过资格检查的目标计划之间的归一化均方根差，再对该组所有访问取均值。"
        "开局按各维搜索宽度归一化，后续按两倍的允许修正幅度归一化。不同口径的误差不直接比大小。"
        "每条记录还单独保留原始教师状态、裁剪结果和执行目标摘要。")
    r.p(f'同状态替换后，{info["timing"].get("immediate",0)} 条在该 48 秒内出现执行差异，'
        f'{info["timing"].get("later",0)} 条直到后续周期才不同，{info["timing"].get("same",0)} 条执行相同。'
        f'{info["equal_reward_different_execution"]} 条执行已改变而回报相同，'
        f'{info["equal_reward_distinct_failures"]} 条同回报记录的失败类别也不同。'
        "配对中的零收益有实际测量依据。未配对的收益和执行差异留空。")
    r.p(f'单次替换出现 {info["rescued"]} 次由失败变成命中，去重后只有 {h["all"]["cases_any_evaluated_rescue"]} 个案例。'
        f'后续修正槽位有 {len(d["unpaired"])} 例找不到符合原规则的改变，仍保留在原 32 例中。'
        "全程教师在后续实际采用的计划可能与通过裁剪的监督目标不同，因此其总回报没有分摊给各条标签。")
    r.p(f'另核对了 R0 至 R8 的 {d["previous_count"]:,} 条历史访问，其中用于拟合 {d["previous_disposition"]["fit"]:,} 条，'
        f'内部留出 {d["previous_disposition"]["holdout"]:,} 条，排除 {d["previous_disposition"]["excluded"]:,} 条。'
        f'在困难组的 {u["fit"]} 个拟合案例中，R9 有 {u["historical_fit_same_initial"]} 个开局能在同一案例的旧拟合记录中找到完全相同的观测与目标。'
        f'后续 {u["n_fit_changes"]:,} 条合格改变中有 {u["historical_fit_same_corrections"]} 条精确匹配。'
        "连续状态很少逐位复现，这个数只说明无法直接照搬历史标签，不能单独证明训练分布覆盖不足。")
    r.title("四　这轮证据能回答什么")
    comp=hard["TT_minus_TS"]
    rejects="、".join(row["case"].replace("ld_","").replace("_"," ") for row in difficult
                     if row["TT_failure_category"]=="CERTIFICATION_REJECTED")
    if not sum(hard[k]["hits"] for k in NAMES):
        r.p(f'在这 14 个困难案例上，全程教师、全程学生与两种交接方式都没有给出成功参照。'
            f'教师全程相对教师开局后由学生续接，{comp["positive"]} 例回报升高、{comp["negative"]} 例降低，平均回报差为 {comp["gain"]:+.3f}。'
            f'全程教师出现认证拒绝的案例为 {rejects}。即使多数回报略有上升，少数严重失败仍可能使平均回报下降。')
    refs=[x for x in read_rows(root/"training_800.csv") if x["hard"]=="True" and x["r0_teacher"]=="COMPLETED_HIT"]
    r.p("在原 128 例中，历史教师命中且学生连续未命中的案例为 "+ "、".join(
        x["case"].replace("ld_","").replace("_"," ") for x in refs)+"。这些案例均属于 F 层。")
    r.p("现有数据不足以将瓶颈单独归因给学生模仿误差。建议把已有全程教师成功参照的 4 个困难案例单列，"
        "与另外 124 个缺少该参照的案例分开。前一组可用于研究模仿误差，后一组应保留可达性未知的判断。"
        "这 4 例均未进入本轮 32 例，不把它们算作本轮新增成功。")
    r.p("当前配对结果支持继续做独立的证据核验。58 个有任务回报证据的位置来自 32 个训练案例，"
        "正收益和负收益都有，重复案例使有效样本量更小。此次没有比较任务回报学习网络与同数据统计基线，"
        "尚不能据此认为继续扩大模仿训练或强化学习已能提高成功率。")
    r.title("五　证据范围与复核方法")
    r.p("云端作业 39582139 于 2026 年 12 月 16 日 16:20:33 至 17:11:27 运行，历时 50 分 54 秒。"
        "分配 48 核，44 个工作进程，退出码 0。记录的程序耗时不包括作业起停、预检和归档。")
    r.p("各策略仍使用 1200 秒的原始任务，满足航程误差不超过 5 km、末速误差不超过 25 m/s 及全部既定条件才算命中。"
        "保持全库 2091 构型、8 秒过渡、真实 OCP 备用接管和冻结版本的前视关闭设置。每个组合完全保留失败和回报。")
    r.p("交叉面板在 F、M 两层各有放回抽取 4 个目标，再有放回抽取 8 个共同扰动列。"
        "两个方法使用同一组行列索引。历史面板以完整配对案例为抽样单位。"
        "均作 10,000 次重采样，报告 2.5% 与 97.5% 分位数。小样本区间为描述性不确定度。"
        "交互项定义为教师续接时替换开局的回报差减去学生续接时替换开局的回报差。")
    r.p("每次成功只说明该方法在该场景中找到一条满足条件的仿真轨迹。所有已试方法均失败的组合仍存在可达性未知的可能。"
        "本次没有更新网络、恢复训练、访问最终测试集或更换成功口径。")
    r.table(["核验项","记录"],[["采集代码",d["source"]],["试验身份",d["experiment"]],
                           ["交叉清单",d["grid_sha"]],["策略摘要",d["policy"]],["教师模型摘要",d["teacher"]],
                           ["物理依赖",d["physical"]],["配置",d["config"]],["结果索引",d["index"]],
                           ["评价程序耗时",fmt(d["elapsed_s"],1)+" 秒"]])
    r.write(root,d,cross,panel)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
