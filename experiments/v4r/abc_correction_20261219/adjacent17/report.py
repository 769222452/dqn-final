"""Standalone Chinese report from the sealed fit and paired evaluations."""
from .effects import effects
from .advantage import frozen
from .common import *


def rows(csvfile):
    with (OUT/csvfile).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write():
    frozen_hash,_=frozen()
    eff=effects(); g=eff['all']
    tr=read(OUT/'fit_report.json');hold=read(OUT/"hold_result.json");dev=read(OUT/"dev_result.json")
    adj=read(OUT/"decision.json");head=read(OUT/"head_result.json")
    check(tr['model']==hold['frozen']==dev['frozen']==adj['frozen']==frozen_hash,'different models')
    check(len(rows("dev_pairs.csv"))==dev['n']==120 and len(rows("hold_pairs.csv"))==hold["n"]==40,
          "incomplete development")
    check(tr["positive"]==g["positive"] and tr["negative"]==g["negative"] and tr["zero"]==g["zero"],
          "label mismatch")
    order=read(OUT/'order_sensitivity.json')
    learn=read(OUT/'learnability.json')
    check(learn['frozen']==frozen_hash,'unexpected training model')
    exposures=read(OUT/'opportunities.json')
    by_group=read(OUT/'group_audit.json')
    check(order["parent"]==model(15)["sha256"] and exposures["policy"]==by_group['frozen']==frozen_hash,"audit identity")
    group={int(x["k"]):x for x in rows('group_pairs.csv')}
    check(len(group)==120 and sum(x["new_hit"]=="True" for x in group.values())==dev['after'],"paired count")
    example=read(OUT/"case_027.json")
    check(example['policy']==frozen_hash and dev['recovered']==[45314027] and not dev['lost'],"update single case narrative")
    applied=[r for r in rows('dev_pairs.csv') if r['intervened']=='True']
    check(len(applied)==dev['applied']==29 and sum(float(r['reward_gain'])==0 for r in applied)==25,"dev action count")
    replay=read(OUT/'controller_replay.json')
    check(len(replay)==2 and all(t["equivalent"] and t["frozen"]==frozen_hash for t in replay),"reload check")
    blank=len(eff["no_trigger"])
    check(blank+g['n']==120,"incorrect training denominator")
    verdict='达到试验采纳条件' if adj["promote"] else '未达到试验采纳条件，保留原 v15'
    q=[f"""# 修正网络退步与相邻档位反事实学习

**{verdict}。** 第 15 代原模型在同一开发集命中 {dev['before']}/120，加入相邻档位选择后命中 {dev['after']}/120。新增 {dev['gains']} 例，丢失 {dev['losses']} 例，平均回报变化 {dev['delta_G']:+.5f}。原 40 例内部验证命中数由 {hold['before']} 变为 {hold['after']}。

本次以 1200 s 闭环终点航程绝对误差不超过 5 km、末速绝对误差不超过 25 m/s 且飞行通过原认证与约束为命中条件。航程目标 2225 至 2275 km、末速目标 1400 至 1500 m/s，训练、内部验证和开发清单分别包含 120、40、120 个不同的目标与扰动配对。原程序、2091 个构型、6 档、8 s 过渡、L2 扰动和保护设置保持不变。沿用 center17 原本关闭真实备用 OCP 和前视保护的设置。使用本机执行，未开放独立测试集。开发集的 v15 对照使用原始归档，内部验证基准在本机重飞，网络未干预的开发案例逐项复核历史轨迹，干预案例核对至干预前。

在开发集上，命中率提高 0.83 个百分点，按场景配对重采样的 95% 区间为 0.00 至 2.50 个百分点。开发集只有一对成败不同，McNemar 双侧精确检验 p=1。内部验证平均回报下降，尚不能认为能稳定恢复旧任务。两套改动分别运行，没有评估二者叠加效果。

![相同观测上的档位变化与配对续飞收益](修正与优势.png)

## 一、修正网络哪里发生了变化

使用 15 轮、每轮 120 个训练任务和 40 个内部验证任务的变构记录。每一代的合格修正样本都累计进入拟合。训练末期共 43,198 条，只有 120 个不同训练场景。原程序在每次拟合内部按教师回归误差保留检查点并判断早停，最终仍按代数更新。相同场景的重复访问不能当作独立新样本。

为排除各代验证样本构成变化，固定所有 14,400 条历史内部验证修正状态，用每代自己的输入归一化计算相同状态下的输出。此处只做条件比较，较早的策略不会在实际飞行中访问全部这些状态。

| 策略 | 归一化教师误差 MSE | 活跃阶段 w 与可执行教师取档不同 | 相对上一代跨档 | 靠近档位边界的跨档 |
|---|---:|---:|---:|---:|"""]
    add=q.append
    a=rows("heads.csv")
    for t in a:
        add(f"| v{t['v']} | {float(t['common_mse']):.7f} | {round(14400*float(t['teacher_w_disagree']))} | {t['flips'] or '—'} | {t['near_flips'] or '—'} |")
    add("""
v14 到 v15 的同状态回归误差略降，8 个早期成功过的任务在 v15 未命中，其中 4 个从 v14 直接丢失。验证状态上有 511 次取档改变，其中 499 次的新输出距分界不超过 0.02。只换归一化参数改变 11 次，只换网络权重改变 514 次。这是受控输入诊断，两项效果会交互，不能相加。v15 整体更接近教师，但会打破一部分原本正确的决定。48 s 更新带有上一计划的记忆，执行后状态发生改变，误差可反复传播。不能将每一次跨档都归为错误。0.02 是这次定义触发机会的宽度。统计以重复访问的状态为单位，不能把 14,400 条当作独立场景。

原始规划标签在进入训练前已按可执行增量裁剪。43,198 条合格修正标签里，有 1,254 条至少一个分量被裁剪，603 条当期阻力分量被裁剪。另有 2 条不符合训练资格，原记录保留。上述选档比较均以可执行教师建议为准。

**修正网络对样本顺序的敏感性。** 原有训练程序每代重新初始化，修正网络种子始终为 18。数据条数从 40,318 增至 43,198 后，相同的随机数会落在不同样本上。复算前 250 个小批次后，同序位的 64,000 次抽取中只有 15 次仍为同一行。每批 256 条中，两个版本平均仅共享 1.50 条不同记录。该数字描述抽样组成，不能直接当成跨档原因的占比。

用原训练函数固定 v15 的数据、标签、标准化、初始化、训练步数上限和内部早停规则，仅改变样本行的排列。内部验证状态保持同一顺序。原排列重新训练后取档完全复现，打乱顺序也能引起数百次跨档。这个对照只测拟合敏感性，未选择或部署任何新排列下的策略。

| v15 数据排列 | 最佳记录步数 | 同状态 MSE | 与原 v15 跨档 | 与可执行教师不符 |
|---|---:|---:|---:|---:|""")
    for z in order["fits"]:
        add(f"| {z['permutation'] or '原顺序'} | {z['best_step']} | {z['normalized_mse']:.7f} | {z['relative_to_v15']} | {z['vs_teacher']} |")
    add("""

**历史选模的局限。** 用相同的 40 个内部验证任务模拟仅在命中数和平均回报都上升且没有新增失败时更新，得到 v3。它在内部验证命中 37/40，在开发集为 94/120。v15 分别为 35/40 和 98/120。单纯采用较早的内部最高点没有改善这组开发结果。

## 二、训练修正网络的独立对照

保留 v15 初始计划，把 v14 修正参数转到 v15 的归一化坐标，先验证函数输出一致。用同一批数据短程继续训练。在第三种拟合里，对旧版已经选到教师目标档位的状态，惩罚当前活跃 w 分量偏离旧输出。全套网络的连续回归损失、档位稳定性和终点命中分别考察。原 v15 与热启动的训练步数不同，只有两种热启动之间控制了其他训练因素。

| 方案 | 同状态 MSE | 对 v14 跨档数 | 由符合教师变为不符 | 由不符变为符合 | 总不符 |
|---|---:|---:|---:|---:|---:|""")
    label=dict(v14="v14",v15="v15",warm="热启动",warm_trust="热启动加保留损失")
    for z in rows("retention.csv"):
        if z["split"]=='hold_all':
            add(f"| {label[z['name']]} | {float(z['normalized_mse']):.7f} | {z['flips']} | {z['correct_to_wrong']} | {z['wrong_to_correct']} | {z['active_w_disagreement']} |")
    add(f"""
加保留损失将 281 次跨档进一步减少到 131 次，同时也限制了部分有益修正。该版本不使用相邻档位网络。内部验证复飞由原 v15 的 {head['before']}/40 变成 {head['after']}/40，新增 {head['gains']}，丢失 {head['losses']}，平均回报变化 {head['delta_G']:+.5f}，新增执行失败或物理越限 {len(head['new_failures'])} 例。这里只验证了热启动与保留项的组合改动，未将它并入下述 v15 分支。

组合改动让内部验证的平均绝对航程误差从 3.910 降到 3.514 km，平均绝对末速误差从 9.99 降到 9.17 m/s。45313000 的航程误差从 −5.945 变为 −2.240 km，恢复命中。但 45313029 的末速误差从 −23.45 变为 −25.29 m/s，超出原容差 0.29 m/s。平均误差变小和命中数增加是两件事。该对照止于内部验证。

## 三、反事实优势的真实信号

保留 v15 的初始与修正网络。每条飞行只允许在第一个靠近分界的修正点选择一次。比较 v15 原档与越过最近分界的一档，在同一状态只改一次 12 s 的阻力请求。保存原计划记忆，不替换升力请求。之后按原策略和新状态飞至任务结束。以原终局回报差作为监督目标，由五个小型网络学习反事实优势。

120 个训练场景中有 {g['n']} 个符合触发规则。其余 {blank} 个保留原飞行，未赋予零标签。{len(eff['controls'])} 个无干预对照复现了原动作、认证通道、构型序列和终点结果。各完整前缀对齐后才计算优势。

| 训练分组 | 配对数 | 正优势 | 零优势 | 负优势 | 救回 | 丢失 | 平均回报差 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for title,r in [('全部',g)]+[(z,eff['phase'][str(i+1)]) for i,z in enumerate(['0 至 400 s 前','400 至 800 s 前','800 s 至终点'])]+[('降一档',eff['direction']['-1']),('升一档',eff['direction']['1'])]:
        avg=f"{r['avg_adv']:+.5f}" if r['n'] else '—'
        add(f"| {title} | {r['n']} | {r['positive']} | {r['zero']} | {r['negative']} | {r['new_hits']} | {r['lost_hits']} | {avg} |")
    add(f"""
{g['target_changed']} 个案例在干预窗口改变了目标构型，{g['cl_change']} 个案例改变了认证升力序列。{g['zero']} 条零优势中有 {g['both_hits_zero']} 条两边都命中，{g['changed_endpoint_zero']} 条虽然终点数值不同但回报相同。二者可重叠。原始任务给所有命中同一回报，不能靠改善命中内误差制造额外正标签。就这一个机会而言，事后选择有利动作在训练清单中最多能额外救回 {g['new_hits']}/120，不能把这个数解释为整个策略空间的上限。

**训练端的改进空间。** 原 v15 命中 95/120。未命中 25 例里只有 17 例符合本轮动作条件，其中仅 1 例换档后命中。假设事先知道这批已测动作的真实结局，挑对每一次最多为 96/120。相反，遇到机会就切换会降至 94/120。这说明单靠扩大网络规模不能解决这批训练任务的覆盖问题。

训练集里有 59 条原轨迹在 800 s 以后仍有可评估的机会，但 44 条已在此前用完唯一允许的决策机会。零优势率高还与原奖励在成功区域内保持常数有关。原任务里正收益和新命中是两个概念。早晚两组的任务构成不同，不能据此推断晚期干预必然更优。

| 基准未命中任务 | 总数 | 有机会 | 无机会 | 无机会且 24 个修正时刻均为最低档并飞短 |
|---|---:|---:|---:|---:|""")
    for s,title in [('fit','训练'),('hold','内部验证'),('dev','开发')]:
        x=exposures['stats'][s]['miss']
        add(f"| {title} | {x['n']} | {x['covered']} | {x['unobserved']} | {x['short_floor']} |")
    add("""
最低档仅指 48 s 计划更新时刻的等升力低阻请求。其他时刻、实际构型、认证升力和过渡锁定仍可能变化。不能由此认定已飞到物理极限。

## 四、优势学习和验证

以场景为单位做五折预测。每折的标准化和拟合只使用该折训练数据。每个场景最多一个动作对，未触发场景不作选择。岭回归只是训练折外对照。所有预测阈值在完整配对采集前固定。

| 训练折外方案 | 干预次数 | 选中正收益 | 选中负收益 | 新增命中 | 丢失命中 | 平均回报差（120 例） |
|---|---:|---:|---:|---:|---:|---:|""")
    for name,key in [('岭回归','ridge_apply'),('五网络集成','apply')]:
        r=tr[key]
        add(f"| {name} | {r['n']} | {r['positive']} | {r['negative']} | {r['gain']} | {r['loss']} | {r['mean_adv_all']:+.5f} |")
    add("""
**成败转换样本稀少。** 111 对中只有 3 对改变任务成败，其回报差平方和占全部回报差平方和的 97.24%。这是相对恒等于零的预测器的平方损失占比。全量拟合后在训练数据上回看能找到唯一的救回案例，但换成场景留出预测时没有找到。

| 预测方式 | 优势预测 MSE（111 对） | 决定换档 | 恢复命中 | 丢失命中 |
|---|---:|---:|---:|---:|""")
    for key,label in [('fit','五网络回看拟合数据'),('oof','五网络折外'),('ridge','岭回归折外'),('no_change','恒预测零优势')]:
        p=learn['predictions'][key]
        add(f"| {label} | {p['mse']:.6f} | {p['n']} | {p['gains']} | {p['losses']} |")
    add("""
五折留出时唯一能挽回命中的训练案例 45312020 在 480 s 从 0 档升至 0.2，回报增加 1.26088。网络给出的保守分数为 −0.02782，未采用。2 个损失命中的动作也都被避开。这一折没有第二个救回命中的样本可用于拟合。五折只隔离了新增优势网络的拟合，作为基准的历史 v15 已在这批原训练任务上学习过。

冻结全训练集拟合的五网络，只有平均预测减网络间标准差大于 0.01 时换档。该分数只是保守决策规则。两组都进行完整复飞，独立检查未干预时重现原轨迹，干预前动作、构型和认证一致。内部验证未达标也仅按原先方案对开发集做一次诊断。

| 任务集 | 触发 | 实际换档 | 原命中 | 新命中 | 新增 / 丢失 | 命中率差及 95% 区间（百分点） | 平均回报差及 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for name,r in [('内部验证',hold),('开发',dev)]:
        h,v=r["ci95"]
        add(f"| {name} | {r['eligible']} | {r['applied']} | {r['before']}/{r['n']} | {r['after']}/{r['n']} | {r['gains']} / {r['losses']} | {(r['after']-r['before'])*100/r['n']:+.2f} [{100*h[0]:+.2f}, {100*h[1]:+.2f}] | {r['delta_G']:+.5f} [{v[0]:+.5f}, {v[1]:+.5f}] |")
    add("""
| 组别 | 平均 G | 平均绝对航程误差 km | 平均绝对末速误差 m/s | 平均变构次数 | 物理越限 | 认证拒绝 | 其他提前退出 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for name,r in [('内部验证',hold),('开发',dev)]:
        for k,who in [('parent','原'),('candidate','新')]:
            j=r[k];cats=j["categories"]
            phys=cats.get("PHYSICAL_CONSTRAINT_VIOLATION",0);refusal=cats.get("CERTIFICATION_REJECTED",0)
            add(f"| {name}·{who} | {j['mean_G']:.5f} | {j['range_mae_completed_km']:.3f} | {j['speed_mae_completed_mps']:.3f} | {j['switches']/j['n']:.2f} | {phys} | {refusal} | {j['n']-j['completed']-phys-refusal} |")
    add(f"""
命中率和平均回报始终纳入全部案例。误差只对完整飞行计算。按场景成对重采样 20,000 次，随机种子 1723。置信区间只反映当前策略和这些任务上的重采样变动，不覆盖重新训练的波动。开发集新增命中为 {dev['recovered'] or '无'}，丢失为 {dev['lost'] or '无'}。

若所有配对的命中状态相同，非参数重采样只能得到零宽的命中差区间。这种退化区间不能证明两策略等效。另取一个内部验证场景，重新加载控制器分别运行诊断模式及默认模式，二者各自与预期轨迹一致。已核对请求、构型、认证索引及通道、命中和终点误差。

## 五、此前退步的 8 例与从未命中的 12 例

本节仅在冻结之后对原 120 个开发任务分组，不使用历史成功状态作为网络特征。各组按 15 代完成情况分开，避免把 8 例、12 例误作全部 22 例。

| 原任务历史 | 案例数 | 触发 | 新策略实际改档 | 原命中 | 新命中 |
|---|---:|---:|---:|---:|---:|""")
    for k,title in [('hit','v15 命中'),('regressed','变构早期曾命中，v15 未命中'),('never','固定与变构 15 代都未命中'),('fixed_only','仅固定曾命中')]:
        z=by_group['parts'][k]
        add(f"| {title} | {z['n']} | {z['eligible']} | {z['changed']} | {z['before']} | {z['after']} |")
    def intervened(k):
        return '执行' if group[k]['applied']=='True' else '未执行'
    add(f"""
历史单次替换曾挽回 027 和 033。027 在 96 s 由 0.4 改为 0.6，符合本次动作条件，网络{intervened(45314027)}该替换。033 曾在 768 s 由 0.2 改为 0 命中，本次首次机会在 576 s，768 s 不属于允许再次决策的时刻。前者可检验网络打分，后者体现时机覆盖受限。014、062 历史成功与 v15 的实际构型序列完全相同，认证升力却有差异，单靠减小阻力分档间距不足以解释这两例。

历史逐案例替换时，仅换回过去的初始网络恢复 0/8，仅换回过去的修正网络与对应归一化恢复 8/8。每条使用其自身最后一次成功版本，有事后选择偏差，只用于定位，不能作为一个可部署策略的成绩。

**开发集的平均收益主要来自 027。** 29 次换档中，25 次前后均命中，2 次回报增加，2 次回报减少。原来未命中的 22 例中，网络改变了 4 例的请求。027 一例的回报增加 1.24158，占全组净增量的 91.9%。067、095 和 119 的终点虽改变，仍未进入容差。没有新增认证拒绝或真实越限。

在 96 s 决策前两条轨迹一致。将 12 s 阻力请求从 0.4 改到 0.6 后，108 s 的速度比基准低 1.62 m/s，航程少 7.5 m。111 s 起，认证升力出现差异。全程 400 个执行步中，认证升力有 94 步不同，目标构型有 32 步不同。到 600 s 仍少飞 0.789 km，但 900 s 已多飞 0.718 km。终点航程误差由 −5.731 km 缩小至 −2.223 km，末速误差由 −20.00 m/s 缩小至 −11.11 m/s。整段的收益包括后续闭环反应，不能解释成“增阻一定增加航程”。案例是事后选取的正例，复现不构成独立泛化证明。

![任务 027 配对轨迹](任务027轨迹差.png)

## 六、结论边界

这是一轮基于终局回报的有限动作策略改进。测量的是第一个接近分界时是否值得换一档。只更换一次请求的信号稀疏，不能据此断言多周期联合优化或全部变构任务的学习上限。下一步优先按早、中、晚期分别在训练集采集可执行分支。在已处最低阻力档且预测航程不足时，单独检验升力修正，在其余状态比较相邻档位与保持原档。保留原成功轨迹、负收益和零收益。需要新的独立场景检验。不能按已看过的开发结果反复挑阈值。

原始训练任务为 120 个，另有内部验证 40 个、开发 120 个。种子 17 只有一套基础策略。五个网络种子为 17、23、31、41、53，是同一套集成。开发集已多次用于定位问题。正式测试未访问，原实验文件保持不变。10 项初始检查和 5 项结果完整性检查全部通过。直接读取的历史记录、内部验证飞行和重新执行的开发飞行使用不同硬件，不能用它们的耗时之比做加速结论。

冻结基准 SHA-256 为 {model(15)['sha256']}。优势策略 SHA-256 为 {frozen_hash}。归档身份为 {META['id']}。具体取值、训练脚本、误差和失败类型见同目录文件。

[顺序敏感性](order_sensitivity.json) · [干预范围](opportunities.csv) · [历史分组](group_pairs.csv) · [同状态比较](heads.csv) · [保留损失对照](retention.csv) · [训练配对](pairs.csv) · [执行差异](execution_effects.csv) · [分折预测](oof.csv) · [内部验证](hold_pairs.csv) · [开发集配对](dev_pairs.csv) · [采纳判定](decision.json)
""")
    (OUT/"实验报告.md").write_text("\n".join(q),encoding="utf8")

if __name__=="__main__":
    write()
