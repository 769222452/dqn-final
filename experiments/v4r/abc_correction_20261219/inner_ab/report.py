"""Write publication-style matched comparison and safety tables after verification."""
from analyse import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Rectangle
def report_files():
    s=read(HOME/'summary.json')
    v=s['v8'];te=s['teacher'];g=v['groups'];h=te['groups']
    def table(file):
        return list(csv.DictReader((HOME/file).open(encoding='utf-8-sig')))
    checks=table('transfer_check.csv')
    ch=[q for q in checks if q['role']=='v8']
    rows=table('paired_results.csv');goals=table('target_hits.csv')
    def pair(a,b):return v['pairs'][b+'-'+a]
    desc={'A':'原执行链','B':'关闭备用 OCP','C':'物理反解＋校正','D':'物理反解＋审计'}
    stat={'COMPLETED_HIT':'命中','COMPLETED_MISS':'飞完未命中','CERTIFICATION_REJECTED':'认证拒绝','PHYSICAL_CONSTRAINT_VIOLATION':'物理越限','AERODYNAMIC_MODEL_DOMAIN_EXIT':'气动域退出','EXECUTION_REJECTED':'执行拒绝'}
    def numbers(x):
        return '|'.join(str(x['statuses'].get(k,0)) for k in stat)
    body=['# 保留构型选择的内层控制配对试验','',
          '## 比较设定','',
          '选择冻结的历史变构 v8（种子 17），在同一批 30 个航程与末速组合、60 个 L2 扰动场、120 个任务上测试。每个任务目标对应 4 个场，每个场包括两个不同的任务。上层使用同一策略权重，基于各自飞行状态闭环决策。没有重新训练、选择新权重或打开新测试集。这里的 v8 与历史 97% 的种子 41 第七代不同。','',
          '|组别|选形输入和攻角生成|真实 OCP 接管|六攻角 SLSQP 校正|',
          '|---|---|---|---|',
          '|A|原双阶段核岭回归代理|开|保留|',
          '|B|原双阶段核岭回归代理|关|保留|',
          '|C|当前马赫数和等升力物理反解|关|保留|',
          '|D|当前马赫数和等升力物理反解|关|关闭|','',
          'A 取自取消作业 39759874 已完整保存的 v8 组。v8 全部 120 例均已返回，教师组缺失的两例不属于此分母。B、C、D 在本机全部重新仿真。另用本机 A 重放 6 例检查平台差异，这 6 例没有并入主表。','',
          '构型库含 2,091 个构型。保持原有 48 s 计划更新、12 s 高层请求和 3 s 认证执行。每个可行升力候选都走原选形器，零档取等升力低阻构型，其余档按相对阻力水平选取。变构锁定期间即使计算了别的候选也不允许提前切换。六个半秒攻角指令先进行名义审核，执行前独立复算，再用受扰真值动力学飞行。保留 8 s 过渡、攻角和变化率限制、可达性检查、所有原任务约束及原来关闭 30 s 前视的设置。D 不使用任何内层学习模型、真实 OCP 求解或 SLSQP 校正，仍有气动表插值、二分反解和证书筛选。没有修改高层模型、原构型映射或动力学。','',
          '## 主要结果','',
          '一次命中要求飞满 1,200 s、航程绝对误差不超过 5 km、末速绝对误差不超过 25 m/s，并满足原安全与执行判据。所有未命中和提前终止均计入 120 例分母。','',
          '|组别|命中|飞完未命中|认证拒绝|物理越限|气动域退出|执行拒绝|命中率|平均回报|平均变构次数|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in 'ABCD':
        z=g[a];body.append(f"|{a} {desc[a]}|{numbers(z)}|{z['hits']/1.2:.1f}%|{z['G']:.4f}|{z['switches']:.2f}|")
    body+=['','|对照（前者减后者）|新增命中|损失命中|净变化（百分点）|探索性 95% 区间（百分点）|两边均完成|航程 MAE（后者→前者，km）|末速 MAE（后者→前者，m/s）|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,q in v['pairs'].items():
        body.append(f"|{k}|{q['gained']}|{q['lost']}|{q['delta_pp']:+.2f}|[{q['ci95_pp'][0]:+.2f}, {q['ci95_pp'][1]:+.2f}]|{q['both_completed']}|{q['mae_km'][0]:.3f} → {q['mae_km'][1]:.3f}|{q['mae_mps'][0]:.3f} → {q['mae_mps'][1]:.3f}|")
    body+=['','相同扰动场中的两个任务作为整体配对重采样 10,000 次，随机种子 20261222。该区间描述当前任务面板的场景抽样波动，不覆盖重新训练、目标分布选择和运行平台带来的不确定性。若两组观测完全相同，退化到零的重采样区间也不等同于普遍等效。','',
           '## 构型选择与计时','',
           '|本机组|已提交周期|有变构的飞行数|不同目标构型数|锁定周期|锁定中不同候选被阻止次数|真实 OCP 调用数|单例中位秒|单例 P95 秒|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in 'BCD':
        z=g[a];body.append(f"|{a}|{z['committed']}|{z['any_switch']}|{z['unique_target_geometries']}|{z['lock_steps']}|{z['blocked_choices']}|{z['solver_calls']}|{z['p50']:.2f}|{z['p95']:.2f}|")
    vlocal=[r for r in rows if r['arm']=='local_A']
    bb=[r for r in rows if r['arm']=='B' and r['actor']=='v8' and r['i'] in {k['i'] for k in vlocal}]
    body+=['',f"逐个提交周期按起始构型、候选索引和当前时间重建变构过程，检查 8 秒进度、起始时间、档位、锁定和实际切换次数。D 相对 B 有 {g['D']['different_geometry']}/120 例在共同执行区间内的目标构型序列发生变化。C 与 D 的最终航程或末速差超过 0.000001 km 或 0.000001 m/s 的有 {pair('C','D')['changed_endpoints']} 例。",
          '',f"A 归档与本机 B 在 {sum(r['same_execution']=='True' for r in ch)}/120 例中具有完全相同的构型端点、请求档位和认证升力索引序列。A 归档的 120 例真实 OCP 调用数为 {g['A']['solver_calls']}。本机 A 与 B 六条校准飞行的分类一致数为 {sum(x['failure_category']==y['failure_category'] for x,y in zip(vlocal,bb))}/6。A 在云端，故不与本机直接计算加速比。B、C、D 的计时含本机飞行和记录钩子，排除核心对象构造与写出压缩包，受到并发和首次预热影响。",
          '',f"本机使用 6 个单线程进程，共 {s['n_local']} 架次。批次总耗时 {s['elapsed']/60:.1f} 分钟。含 360 次 v8 对照、6 次本机 A 复核，以及 36 次教师复测。",'',
          '## 教师困难案例复测','',
          '从 A 教师已返回的 118 条记录中抽出原有 8 次认证拒绝和 4 次物理高度越限。另有 1 次气动域退出、2 次中断未完成，均不纳入这项预选复测。该样本由失败结果选取，不能推断总体命中率。','',
          '|教师执行组|命中|飞完未命中|认证拒绝|物理越限|气动域退出|执行拒绝|真实 OCP 求解调用|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in 'ABCD':body.append(f"|{a}|{numbers(h[a])}|{h[a]['solver_calls']}|")
    body+=['',f"同一批 12 例，冻结 v8 各组命中数为 "+'、'.join(f"{a} 组 {g[a]['stress_hits']}/12" for a in 'ABCD')+"。认证拒绝表示尚未执行下一步，没有候选获得证书。它和实际飞行超限分开统计。提前停止的轨迹也没有记作成功。",'',
          '### 逐例结果','',
          '|种子和场内序号|目标 km|目标 m/s|A|B|C|D|',
          '|---|---:|---:|---|---|---|---|']
    for i in read(P/'meta.json')['teacher_stress']:
        q=[v for v in rows if v['actor']=='teacher' and int(v['i'])==i]
        body.append('|'+q[0]['case_id'].split('witness0_')[-1]+'|'+q[0]['target_range_km']+'|'+q[0]['target_speed_mps']+'|'+'|'.join(stat[x['failure_category']] for x in q)+'|')
    body+=['','## 证据与适用范围','',
           '原始日志的 FAST_APPROXIMATE 为环境通道名称，不能单凭它确认代理已启用。C、D 在独立实例中使用 PhysicalBaseline，执行钩子检查两个阶段的物理来源、独立再积分与证书审计，未注入备用求解器。A、B 的代理为核岭回归，和高层策略网络不同。关闭备用求解器的 B 仍可能留下 TRUE_OCP_DISABLED 请求事件，以实际 solver_calls 统计是否调用求解。','',
           '本次固定单一权重，数据来自已用过的训练目标和新扰动，属于控制器消融诊断。不足以认定重新训练后的水平、未见目标泛化或全局安全性。禁止把调整失败分类当作增加成功数。','',
           '[逐例数据](paired_results.csv) · [目标统计](target_hits.csv) · [跨平台核查](transfer_check.csv) · [配对统计](summary.json) · [分组与清单](paired/meta.json)']
    (HOME/'内层控制对照报告.md').write_text('\n'.join(body)+'\n',encoding='utf8')
if __name__=='__main__':report_files()
