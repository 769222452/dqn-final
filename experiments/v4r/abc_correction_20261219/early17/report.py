"""Create the paired development and replication report from audited, frozen records."""
from .analysis import *
import html
def lab(keys):
    return '、'.join(f'{k%1000:03}' for k in sorted(keys)) or '无'
def fmt(d):
    return f"{d['hits']}/{d['n']}（{d['pct']:.2f}%）"
def perf(s):
    a=s['stats']['final']
    return fmt(a)
def pair(s):
    return f"新增 {len(s['plus'])} 例，损失 {len(s['minus'])} 例，净变化 {s['pp']:+.2f} 个百分点"
def ci(s):
    return f"[{s[0]:+.2f}, {s[1]:+.2f}]"
def main():
    done=load(ROOT/'complete.json');protocol=load(ROOT/'protocol.json')
    o=load(R/'results.json');p=o['panels'];a=o['training']
    dev=p['dev'];new=p['repeat']
    choice=load(ROOT/'selection.json');setting=choice['cv'][choice['chosen']]['setting']
    m=choice['constant'];window=('沿用原 ARS' if m=='base'else f'从 {ACTIONS[m][0]} s 开始，持续 {ACTIONS[m][1]} s')
    lines=[]
    w=lines.append
    w('# 开局与干预时长学习能否突破 95%？')
    w('')
    w('种子 17 的冻结策略在原开发集命中 **'+perf(dev)+'**。'+('严格超过 95%。'if o['goal']else
      f"超过 95% 至少需要 115 例，本轮还差 {115-dev['stats']['final']['hits']} 例。"))
    w('与上轮策略逐例配对，'+pair(dev['pairs']['previous'])+'。新目标复核命中 **'+perf(new)+'**。')
    w('')
    w('## 1　相同目标、相同扰动下的比较')
    w('')
    w('|数据组|策略|命中|平均回报|航程绝对误差均值 km|末速绝对误差均值 m/s|中断 / 真实越限|平均切换次数|')
    w('|---|---|---:|---:|---:|---:|---:|---:|')
    tags={'fit':'训练','hold':'内部验证','dev':'原开发集','repeat':'新目标复核'}
    roles={'base':'原 ARS','previous':'上轮策略','constant':'固定时间窗口','final':'本轮策略'}
    for t,name in tags.items():
        for key,label in roles.items():
            if key not in p[t]['stats']:continue
            q=p[t]['stats'][key]
            w(f"|{name}|{label}|{fmt(q)}|{q['G']:.4f}|{q['dD']:.2f}|{q['dV']:.2f}|{q['fail']} / {q['violations']}|{q['switches']:.2f}|")
    w('')
    w(f'各策略均允许变构。固定时间窗口由训练集选出，{window}。上轮策略的数据来自作业 39773088，仅在原有面板可比。原 ARS 和固定时间窗口在三组留出场景都重新运行。命中率和回报保留全部任务，绝对误差只统计正常飞完的任务。')
    w('')
    w('![配对对比](命中率与配对差.png)')
    w('')
    w('|数据组|本轮相对于|新增 / 损失|命中净变化（百分点）与 95% 区间|回报差与 95% 区间|')
    w('|---|---|---:|---:|---:|')
    for t in ['hold','dev','repeat']:
        for key,q in p[t]['pairs'].items():
            w(f"|{tags[t]}|{roles[key]}|{len(q['plus'])} / {len(q['minus'])}|{q['pp']:+.2f} {ci(q['ci_pp'])}|{q['dG']:+.4f} {ci(q['ci_G'])}|")
    w('')
    w('同一配对一起重采样 20,000 次，报告百分位区间。新目标复核中，60 个独立目标各用两种新扰动，按目标整组重采样。区间反映场景抽样波动，不含独立重复训练的差异。只有一个种子，且原开发集已参与历史方法设计，正式测试集仍封闭。')
    w('')
    w('原采纳条件要求内部验证与原开发集各自的命中数和平均回报都超过原 ARS，中断和真实越限均不增加。'+('本次通过。'if o['accept']else '本次未通过。')+'超过 95% 是另一个单独判断。')
    w('')
    w('## 2　三个修改带来的证据')
    w('')
    w('**提前介入。** 原方法最早在 288 s 预警。现在从 0 s 开始，在 0、48、96、192、384、528、912 s 七个机会中，依据当前观测和原计划输出决定是否等待。一次飞行至多激活一段干预。')
    w('')
    w('**学习时长。** 22 种窗口覆盖各自可用的持续时间。只有请求最低阻力档时，才在同一升力条件下按候选阻力和初始构型在候选攻角下的阻力以 3 比 1 重新排序。选中窗口与执行构型变化分别核对。')
    w('')
    w('**完整对照。** 原 ARS 训练面板的全部 120 例均评价 22 种时间窗口，共 2,640 个实际回报差。'
      f"其中正值 {a['positive']}、负值 {a['negative']}、零值 {a['zero']}。包含原策略的 2,760 条记录按任务和每 3 秒状态去重后，有 {a['unique']} 条不同轨迹。")
    w('')
    w(f"原本 {a['miss']} 例未命中，其中 {a['any']} 例至少有一个窗口命中。{a['early']} 例可由不晚于 192 s 开始的窗口救回，其中 {a['only_early']} 例在对应晚期窗口均未命中。原本短缺超过 10 km 的 {a['severe']} 例中有 {a['early_severe']} 例存在早期成功轨迹。这是搜索证据，在线部署时不能事后选轨迹。")
    w('')
    w('![训练样本的收益与损失](训练窗口与命中.png)')
    w('')
    w(f"五折按训练场景划分，折内拟合终点误差岭回归。选中的方法使用 {setting['k']} 个近邻，比较"+('介入和等待后再选的回报'if setting['wait']else'介入和始终不介入的回报')+
       f"，预估增益需超过 {setting['threshold']}。这一设置在选择阶段的折外命中为 {a['cv']['hits']}/120。ARS 骨干在同一训练组上已有训练历史，折外值只用于外层选择。最终用全部训练场景重拟合并冻结。")
    w('')
    w('|数据组|启动干预|实际构型序列有变化|启动时间与例数（秒）|时长与例数（秒）|')
    w('|---|---:|---:|---|---|')
    def distribution(q):
        return '，'.join(f'{k} s × {q[k]}' for k in sorted(q,key=int))or '无'
    for t,name in tags.items():
        q=p[t]
        w(f"|{name}|{q['interventions']}|{q['changed']}|{distribution(q['start'])}|{distribution(q['durations'])}|")
    w('')
    w('## 3　哪些任务仍然失败')
    w('')
    w('|数据组|仅航程不合格|仅末速不合格|两项不合格|中断|真实越限|')
    w('|---|---:|---:|---:|---:|---:|')
    for t,name in tags.items():
        q=p[t]['stats']['final']
        w(f"|{name}|{q['D_only']}|{q['V_only']}|{q['both']}|{q['fail']}|{q['violations']}|")
    w('')
    w('上表终点分类按正常飞完的任务统计，真实越限为独立统计项。下表按原开发集扰动编号末三位列出本轮未命中例，误差为实际值减目标值。')
    w('')
    w('|编号|目标 km / m/s|原 ARS|上轮|固定窗口|航程误差 km|末速误差 m/s|起点 / 时长 s|')
    w('|---|---:|---:|---:|---:|---:|---:|---:|')
    groupdev=group('dev')
    for j,r in enumerate(groupdev['final']):
        if r['hit']:continue
        comp='|'.join('命中'if groupdev[role][j]['hit']else'未中'for role in ['base','previous','constant'])
        active=f"{int(r['start'])} / {r['duration']}"if r['applied']else'等待到底'
        w(f"|{r['k']%1000:03}|{r['targetD']:.2f} / {r['targetV']:.2f}|{comp}|{r['dD']:+.2f}|{r['dV']:+.2f}|{active}|")
    w('')
    w('相对上轮，新增命中编号为 '+lab(dev['pairs']['previous']['plus'])+'。原成功变为失败的编号为 '+lab(dev['pairs']['previous']['minus'])+'。')
    w('')
    w(f"新目标复核中，两种扰动均命中的目标有 {new['repeat_both']['final']}/60，仅命中一种扰动的有 {new['repeat_one']['final']}/60。对照组中，原 ARS 在两种扰动下都命中 {new['repeat_both']['base']}/60，固定窗口为 {new['repeat_both']['constant']}/60。")
    w('')
    w('## 4　实验边界与核验')
    w('')
    w('目标航程和末速在 2225–2275 km、1400–1500 m/s 区间独立均匀取样。L2 扰动下安全飞满 1200 秒、航程绝对误差不超过 5 km、末速绝对误差不超过 25 m/s 才计命中。沿用 2091 个构型、8 秒过渡和指令锁定、双阶段代理与后置校正、3 秒认证和 0.1 秒独立审计。沿用本轮已关闭的真实 OCP 备用接管和 30 秒前视设置。')
    w('')
    w(f"Slurm 作业 {done['job']}，{done['workers']} 个工作进程，共 {done['flights']} 架次，驱动计时 {done['elapsed']:.1f} 秒。包括 120 条训练基线、2640 条训练干预、120 条冻结重放、3 条重载和 840 条验证、开发及复核飞行。原始仿真源码版本为 {c.PIN}。")
    w('')
    w(f"训练提交 {protocol['run_source']}。冻结文件 output/frozen.json 的内容标识为 {done['model']}。完整训练回放按选中的起点和时长匹配对应轨迹。新增外层选择器使用原回报训练，原有两张网络保持冻结，未从头重训骨干。")
    w('')
    w('可查阅 decisions.csv 逐例核对决策与命中，windows.csv 比较全部时间窗口，fit_coverage.csv 检查训练覆盖，misses.csv 保留失败，training_cv.csv 给出所有折外选项。原始执行轨迹位于 output/flights，分组清单和训练选择依据在 output/cohorts.json 与 output/selection.json。')
    put(R/'实验总结.md','\n'.join(lines)+'\n')
if __name__=='__main__':main()
