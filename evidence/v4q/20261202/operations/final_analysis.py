"""Descriptive analysis of frozen V4Q results. Runs no flight or optimizer."""
from pathlib import Path
import collections
import csv
import json

ROOT = Path('E:/work/target-rl-v4q-20261202')
OUT = ROOT/'runs/v4q_20261202/F8D2000B'
REPORT = OUT/'report'

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def table(name):
    return list(csv.DictReader((REPORT/name).open(encoding='utf-8-sig', newline='')))

rows = [read(p)['result'] for p in (OUT/'store/results/flights').glob('*.json')]
diagnostics = table('controller_diagnostics.csv')
detail = {}
for method in ['Q09', 'Q10', 'Q11', 'Q12']:
    part = [r for r in rows if r['method'] == method]
    stops = collections.Counter()
    for r in diagnostics:
        if r['method'] == method:
            stops.update(json.loads(r['stops']))
    levels = collections.Counter(str(d['requested_w']) for r in part for d in r['decisions'])
    detail[method] = dict(stops=dict(stops), requested_w=dict(levels),
        hits=sum(r['hit'] for r in part),
        mean_wall_s=sum(r['wall_s'] for r in part)/len(part),
        mean_forecast_wall_s=sum(r['controller']['nominal_prediction_wall_s'] for r in part)/len(part),
        mean_switches=sum(r['n_switches'] for r in part)/len(part))

q12_misses = [{k:r[k] for k in ['case','stratum','dD_km','dV_mps','reason']}
             for r in sorted(rows,key=lambda r:r['case']) if r['method']=='Q12' and not r['hit']]
terminal = read(REPORT/'fixed_plan_terminal_prediction_audit.json')['rows']
paired = [r for r in terminal if r['actual_completed'] and r['plan']['complete'] and r['no_brake']['complete']]
terminal_stats = dict(total=len(terminal), paired=len(paired),
    excluded_actual_not_completed=sum(not r['actual_completed'] for r in terminal))
for mode in ['plan','no_brake']:
    terminal_stats[mode] = dict(
        D_mae_km=sum(abs(r[mode]['endpoint'][0]-r['actual_range_km']) for r in paired)/len(paired),
        V_mae_mps=sum(abs(r[mode]['endpoint'][1]-r['actual_speed_mps']) for r in paired)/len(paired))
detail['Q12_misses'] = q12_misses
detail['Q09_terminal_prediction'] = terminal_stats
detail['status'] = 'post_run_descriptive_no_new_flights_no_parameter_changes'
(REPORT/'interpretation_metrics.json').write_text(json.dumps(detail,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

text = '''# V4Q-1 至 V4Q-3：结果与原因

本轮已完成预先冻结的 240 个任务。最明显的收益来自把既有 strong-PC 接入原认证执行链：20 个开发场景成功 17 个，其中较难的 M 层成功 13/16。新加的 8 种规则没有扩大旧计划的成功场景集合，新写的分段 CL 联合 PC 仅成功 1/20。

这表明：现有物理模型与认证链中存在明显的联合控制空间；本轮的有效方案来自经典反馈控制。尚未进行神经网络拟合或强化学习训练。

## 1. 核心对照

所有方法共用同一批 16 个 M 层和 4 个 F 层训练场景、目标、原完整状态与认证执行链。OLD_04 是起点规则，OLD_08 是按原 32 训练场景平均回报选出的最佳旧固定计划；旧结果只读复用。

|方法|成功数|M 层成功数|平均绝对航程误差 km|平均绝对末速误差 m/s|真实越限|认证拒绝|
|---|---:|---:|---:|---:|---:|---:|
|原始规则 OLD_04|2/20|1/16|9.855|58.376|0|0|
|最佳旧固定计划 OLD_08|2/20|2/16|6.030|60.416|0|0|
|名义数值规划 Q09|0/20|0/16|126.915|57.155|0|5|
|无后续制动预测的联合 PC：Q10|1/20|0/16|118.138|60.731|1|2|
|计划相关预测的联合 PC：Q11|1/20|0/16|126.236|57.349|1|2|
|同认证链 strong-PC：Q12|17/20|13/16|5.569|14.311|0|0|

表中提前终止任务的误差采用终止时状态；它们未被删除，不能当作飞满 1200 s 的终点。各方法完整记录见 all_flights.csv。

Q12 相对原规则成功率提高 75 个百分点，按完整场景配对重采样的 95% 区间为 [55,95] 个百分点；平均回报差为 +1.38385，区间 [0.94471,1.75163]。相对最佳旧固定计划，成功率差也是 +75 个百分点，区间 [50,95]。这些是本批开发场景的描述性统计，不是新独立测试集的性能结论。所有四个经典方法的配对结果均保留在 all_classical_paired_comparisons.csv。

## 2. V4Q-1：预测问题确实存在，但修正预测不等于控制成功

原控制器将后续 CL 固定在当前值、变构请求固定为 w=0 进行预测，随后实际反馈仍会改变 CL 和制动。因此该预测能提供制动需求信号，却不能区分候选计划的联合效果。

在 Q12 实际执行制动的 371 个完整 48 s 窗口中，使用同一状态、同一候选计划配对比较：

|预测方式|航程预测 MAE km|速度预测 MAE m/s|
|---|---:|---:|
|强制后续 w=0|0.6212|26.2033|
|考虑实际候选计划|0.1101|4.9037|

这是短窗口预测校准，不能等同于全程末端预测精度，也不能单凭这张表推断成功率提升的因果归属。

另对 Q09 已冻结的全程计划做事后末端预测审计，共 40 次名义计算，不新增认证飞行。15 条实际飞完的配对结果中，计划相关预测的航程/末速 MAE 为 84.65 km/59.59 m/s，无制动预测为 133.83 km/155.07 m/s。另 5 条实际认证拒绝的记录完整保留，不纳入“1200 s 终点预测误差”。长时域误差仍明显超过任务容差。

## 3. V4Q-2：简单增加制动档位没有解决协调问题

Q01—Q08 共 160 个任务，只有 1 个 F 层成功，M 层没有成功。与旧 16 计划合并后，M 层事后可完成数仍为 2/16，20 场景总体仍为 5/20。

弱制动 Q01 的航程单项达标 17/20，但末速单项仅 1/20；较强制动 Q04 的末速单项达标 9/20，而航程单项为 0/20。这里单项达标要求相应终点容差且无任务失败。结果显示当前规则存在航程与速度之间的取舍，不能靠增加一个固定制动档位同时满足两者。

Q06 在 case 9 的 1173 s 出现 Mach 下限轻微越界，最低 Mach=3.49996018，仍按原判据计为真实物理越限，没有放宽容差。

## 4. V4Q-3：新 CL 参数化失败，既有反馈参数化获得收益

Q11 的 497 次重规划中，349 次因为基准名义预测未完整飞完而保留原计划，47 次因为有限差分预测不完整而保留原计划，合计 396/497（79.7%）。其 1980 次高层控制请求中，1943 次请求 w=0，只有 37 次请求非零档位。该控制器没有有效利用预定的多档制动能力。

Q12 使用三段动压比 r 与制动 w 的反馈参数化，在线按状态生成升力需求，再映射为原 CL 增量和六档变构请求。原 strong-PC 的优化器在名义基准轨迹不完整时仍尝试寻找满足裕度的校正；Q11 则在这一情形直接停止当前校正。Q12 的日志也包含不完整名义候选，不能把这些候选误计为真实飞行失败。两者的参数化、归一化、有限差分和候选处理均不同，本轮不能将收益单独归因于某一项。

Q12 实际使用全部六档请求，平均构型切换 10.3 次；单条真实认证飞行平均墙钟 96.76 s，其中新增控制器的名义预测平均 5.35 s。时间来自本机 5 进程并行条件，包含本轮记录开销；旧基线的历史墙钟不作为严格加速比。

Q09 的全部 20 次数值规划都触及 150 次名义求值预算，不能当作充分收敛的全控制空间最优参考。Q10 与 Q11 都只有 1/20 成功，说明仅切换是否考虑制动预测，没有修复当前 CL 参数化与求解流程的困难。

Q12 的三个未命中场景均正常飞满 1200 s：

|case|航程误差 km|末速误差 m/s|未达标项|
|---|---:|---:|---|
|7|+10.8153|−15.5786|航程|
|9|−69.1539|+103.8527|航程与末速|
|25|+9.2814|+31.2320|航程与末速|

## 5. 完整性、安全与判定

新增 240 个任务全部有终态记录，228 条飞满 1200 s，20 条命中、208 条正常飞完未命中；另有 3 条真实 Mach 下限越界、9 条认证拒绝。20 是跨不同方法的任务成功数，不是 20 个不同场景全部成功。3 条越限分别为 case 9 的 Q06/Q10/Q11；9 条拒绝为 Q09 的 case 9/13/19/21/31，Q10 的 case 13/19，Q11 的 case 13/19。完整末次裕度见 DELIVERY_VERIFICATION.json。

把旧计划与所有新方法的成功集合取并集，可覆盖 18/20（M 层 14/16、F 层 4/4）。这是事后选择的覆盖上限；可实际部署的 Q12 本身是 17/20、M 层 13/16，两个数字不可混用。

1. 控制能力方面：本轮发现了显著的实际改善空间，Q12 在同认证链中已实现大部分改善。
2. 学习能力方面：本轮未训练网络，不能回答神经网络是否超过 Q12。
3. 下一步：应将 Q12 作为强经典基线，先冻结并验证其泛化，再研究成功反馈参数化下的计划选择；当前数据不足以直接宣称计划级强化学习成功，也不支持继续按失败的 Q11 直接扩大训练。

## 6. 运行与复现

冻结科学提交 0e37654157dba0be1947ca7602281f1404ddfc46；本地分支 joint-plan-v4q-20261202。新增 6 个文件；原 144 个科学源码文件与依赖哈希保持一致。69 项相关测试通过，真实链 12 s 检查通过。未修改物理条件、判据、OCP 预算，未重试失败科学任务。

规则阶段 3104.42 s（51 分 44 秒），经典阶段 2276.35 s（37 分 56 秒），两阶段墙钟合计 89 分 41 秒。正式运行从北京时间 11:38:16 至 13:09:28，含阶段间检查约 91 分 12 秒；代码开发、测试、最终审计与打包另计。

本文件与 interpretation_metrics.json 为运行结束后的解释性审计；原冻结报告 V4Q_REPORT_ZH.md、verdict.json 与全部原始结果保留，不覆盖科学结果。
'''
(REPORT/'INTERPRETATION_ZH.md').write_text(text,encoding='utf-8')
(OUT/'START_HERE_ZH.md').write_text('''# V4Q-1—V4Q-3 交付入口

优先阅读 [结果与原因](report/INTERPRETATION_ZH.md)，然后查看 [运行汇总](RUN_SUMMARY.md)。

- 本轮完成 240 个任务，228 条飞满 1200 s；没有训练网络。
- 同认证链 strong-PC：17/20 成功，M 层 13/16，零真实越限、零认证拒绝。
- 新分段 CL 联合 PC：1/20 成功；八条新增规则未扩大原成功集合。
- 完整逐条数据：report/all_flights.csv（240 条新增 + 320 条引用旧计划）。
- 方法统计：report/method_comparison.csv；全部经典配对比较：report/all_classical_paired_comparisons.csv。
- 原始单任务结果：store/results/flights/；每条飞行全部认证/控制日志：attempts/。
- 预测检查：report/paired_prediction_summary.csv、fixed_plan_terminal_prediction_audit.json。
- 科学协议：源码 experiments/v4q_20261202/PROTOCOL.md；依赖与身份：identity.json。
- 文件校验：SHA256SUMS；原始日志/表格核对：report/DELIVERY_VERIFICATION.json。

数据均来自开发场景。事后可完成集合与部署方法命中率分开，失败未删除，未按结果更改参数。
''',encoding='utf-8')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
tab=table('method_comparison.csv')
methods=['OLD_04','OLD_08','Q09','Q10','Q11','Q12']
names=['原始规则','最佳旧固定计划','名义数值规划','联合 PC：无制动预测','联合 PC：计划相关预测','同认证链 strong-PC']
vals=[next(r for r in tab if r['method']==m and r['stratum']=='all') for m in methods]
fig,ax=plt.subplots(figsize=(9,4.6))
ys=list(range(len(methods)))
bars=ax.barh(ys,[100*float(r['hit_rate']) for r in vals],color=['#8C9AA8']*2+['#C98B3C']*3+['#157E88'],height=.62)
ax.set_yticks(ys,names);ax.invert_yaxis();ax.set_xlim(0,104);ax.set_xticks([0,20,40,60,80,100])
ax.set_xlabel('任务成功率 / %');ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
for b,r in zip(bars,vals):ax.text(b.get_width()+1.5,b.get_y()+b.get_height()/2,f"{r['hits']}/20",va='center')
ax.set_axisbelow(True);ax.grid(axis='x',color='#E3E8EE',lw=.7)
fig.tight_layout();fig.savefig(REPORT/'key_method_success_rates.png',dpi=240);fig.savefig(REPORT/'key_method_success_rates.pdf');plt.close(fig)
print(json.dumps({'results':len(rows),'report':str(REPORT/'INTERPRETATION_ZH.md'),'new_flights':0},ensure_ascii=False))
