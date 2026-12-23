"""Chinese quantitative review. Only use completed, corrected flights for paired comparisons."""
from .metrics import *
import html,re
def lines():
    p=load(R/'配对统计.json')
    x=p['dev'];new=x['policy'];b=x['baseline']
    y=rows('dev');v=[r for r in y if r['role']=='final']
    q=rows('diagnostic');train=rows('actions');w=load(R/'存在性证据.json')['selected']
    o=load(R/'首次预警五折.json')
    fix=load(ROOT/'fixed/complete.json')
    m=load(ROOT/'fixed/frozen.json');original=load(ROOT/'frozen.json')
    check(m['rule']==original['rule'] and m['warning']==original['warning'] and m['backbone']==original['backbone'],'refitted')
    check(len(v)==len(w)==120 and new['hits']==sum(r['hit']for r in v),'denominator')
    a=['# 120 个任务都有命中轨迹，统一策略能选中多少？','']
    add=a.append
    add(f"同一套冻结策略在开发集命中 **{new['hits']}/120（{new['hits']/1.2:.2f}%）**，原 ARS 命中 {b['hits']}/120。相同目标、相同扰动下新增 {len(x['plus'])} 例，损失 {len(x['minus'])} 例，净变化 {new['hits']-b['hits']:+d} 例。"+('超过 90%。'if new['hits']>108 else f"严格超过 90% 需要 109 例，尚差 {109-new['hits']} 例。"))
    add('')
    add(f"固定目标与扰动逐一找解时，**120/120 均已找到一条完整命中轨迹**。这些轨迹取自不同控制方案，使用了事后信息。这个数字说明这批仿真案例有解，无法代表在线选择能力。所有数值只针对本项目的 L2 失配仿真，未检验新任务或新扰动上的泛化能力。")
    add('')
    add('## 1　统一策略的配对结果')
    add('')
    add('|数据组|控制方法|命中|平均回报|航程绝对误差均值 km|末速绝对误差均值 m/s|平均切换次数|中断 / 真实越限|')
    add('|---|---|---:|---:|---:|---:|---:|---:|')
    for key,name in [('fit','训练'),('hold','内部验证'),('dev','开发')]:
        for role,lab in [('baseline','原 ARS'),('policy','预警与干预')]:
            r=p[key][role]
            add(f"|{name}|{lab}|{r['hits']}/{r['n']}|{r['g']:.4f}|{r['distance']:.2f}|{r['velocity']:.2f}|{r['mean_sw']:.1f}|{r['fail']} / {r['viol']}|")
    add('')
    add('命中率与回报包含全部任务，误差按正常飞完的任务计算。每个目标与一个独立扰动绑定，按完整配对场景有放回抽样 20,000 次。下表为 95% 百分位区间，p 值为双侧精确 McNemar 检验。')
    add('')
    add('|组别|命中净变化及区间（百分点）|回报净变化及区间|配对 p 值|')
    add('|---|---:|---:|---:|')
    for key,label in [('hold','内部验证'),('dev','开发')]:
        d=p[key];l,h=d['ci_pp'];g,j=d['ci_G']
        add(f"|{label}|{d['pp']:+.2f} [{l:+.2f}, {h:+.2f}]|{d['dG']:+.4f} [{g:+.4f}, {j:+.4f}]|{d['exact']:.4g}|")
    add('')
    add(f"预先规定内部验证与开发均须提高命中数和平均回报，并且中断和物理越限均不增加。本轮{'通过'if p['accepted']else '未通过'}。训练集选择时包含样本自身。两组留出场景均有历史开发使用，单种子区间没有纳入训练随机性，正式测试集未开启。")
    add('')
    add('开发集新增命中为 '+labels(x['plus'])+'。损失为 '+labels(x['minus'])+'。编号取扰动种子末三位。')
    add('')
    add('![配对误差](开发集误差配对.png)')
    add('')
    add('图中仅列出至少有一方未命中的任务，两列位于各自合格带且安全飞完才算命中。')
    add('')
    add('## 2　同一任务能否飞到')
    add('')
    add('每个任务核对同一目标、同一扰动、完整 400 步认证执行、末端误差与真实约束裕度。给原策略 19 个未命中任务分别执行 39 个预先固定的对照，741 次全部正常飞完，170 次命中。按任务编号及每 3 秒的高度、速度、航迹角和航程严格去重后为 601 条状态序列，共有 18 个不同任务至少命中一次。')
    add('')
    add('|取证方式|新增覆盖|条件|')
    add('|---|---:|---|')
    add('|原 ARS|101|沿用原策略和原选形|')
    add('|d07|13|0 秒起改变最低档选形排序，持续 672 秒|')
    add('|d25|4|528 秒起改变最低档选形排序，持续 672 秒，另有 3 个与 d07 重合|')
    add('|d00|1|092 号只修改初始升力指令的记忆值，原物理初态保持不变|')
    add('|x01|1|111 号在 192 秒启动，持续 768 秒，属追加试验|')
    add('')
    add(f"这份清单在诊断完成后按最少规则覆盖构造。120 条记录的最大绝对航程误差为 {max(abs(z['dD'])for z in w):.3f} km，最大绝对末速误差为 {max(abs(z['dV']) for z in w):.3f} m/s，最小归一化裕度为 {min(z['margin'] for z in w):.5f}。具体规则见逐任务命中轨迹.csv。d00、d07 与 d25 仅在原失败组试验，无法推断把它们普遍用于原本成功的任务会损失多少。")
    add('')
    add('![干预矩阵](任务证据矩阵.png)')
    add('')
    add('矩阵最右 39 列仅含预定干预，不含 111 号的追加试验。左侧历史列按以往相同 19 例的高层及直接低层干预记录汇总。旧方法额外命中过 10 个高层任务和 2 个低层任务，这次重新给出的 120 条轨迹均来自本轮。')
    add('')
    add('### 对 111 号的追加复核')
    add('')
    add('云端预定方案没有一次命中这个任务。单独在 Windows 上追加 8 次对照并另跑一次基线，6 次命中。保持起始时刻、正则权重、其余控制和扰动不变时，以下对比隔离了干预持续时间的影响。')
    add('')
    add('|持续时间 s|航程误差 km|末速误差 m/s|命中|')
    add('|---:|---:|---:|---|')
    for r in rows('111追加诊断')[:4]:
        add(f"|{r['duration']}|{r['dD']:+.3f}|{r['dV']:+.2f}|{'是'if r['hit']else '否'}|")
    add('')
    add('跨平台核对发现 Linux 和 Windows 的物理状态有浮点尾差，因此在 Windows 重跑基线以严格比较介入前的轨迹。两平台同一基线和 d16 均有相同执行记录及判定，四个状态量全程最大绝对差低于 4×10⁻⁹（原生单位）。追加试验不参与任何模型选择。')
    add('')
    return a

def main():
    a=lines();add=a.append
    v=[r for r in rows('dev') if r['role']=='final' and not r['hit']]
    diag=rows('diagnostic')
    w={r['seed']:r for r in load(R/'存在性证据.json')['selected']}
    add('## 3　剩余 13 个任务在哪里失去机会')
    add('')
    add('13 例都正常飞完，均有航程误差超出 ±5 km，其中 6 例还超出末速容差。12 例航程不足，092 号超出航程。21 次预警覆盖了原 19 次失败中的 17 次，4 次误报没有损失命中。20 条轨迹实际改变，092 号没有改变构型序列。')
    add('')
    add('|任务|首次预警 s|原航程 / 末速误差|统一策略误差|成功方案|同一条成功轨迹的误差|')
    add('|---|---:|---:|---:|---|---:|')
    out=[]
    for z in v:
        k=z['k'];q=w[k]
        alarm=int(z['start'])if z['start']!=''else '无'
        add(f"|{code(k)}|{alarm}|{z['base_dD']:+.2f} / {z['base_dV']:+.2f}|{signed(z)}|{q['role']}|{signed(q)}|")
        out.append(dict(seed=k,alarm_s=alarm,finalD=z['dD'],finalV=z['dV'],shape_changed=z['n_shape']>0,
                        found=q['role'],witnessD=q['dD'],witnessV=q['dV'],path=q['source']))
    check(len(v)==13 and all(abs(r['dD'])>5 and not r['failed'] for r in v)and sum(abs(r['dV'])>25 for r in v)==6,'failure audit')
    table('剩余13个任务.csv',out)
    add('')
    add('表中误差为实际值减目标，单位依次为 km 和 m/s。017、018 没有被预警。其余任务中，092 虽然触发，但实际轨迹没改变。111 的关键证据来自延长干预。其余 9 例预警后已经改变轨迹，仍未同时达标。')
    add('')
    add('**11 个剩余任务在起飞即启用 d07 的对照中命中。** 统一策略最早要等到 288 秒才能介入。对相同的 19 个原失败任务，固定权重 0.25、持续时间 672 秒，改从 0、192、528 秒开始，分别命中 13、12、7 个。最早和最晚的方案共同命中 3 个任务，另有 10 个只在早方案命中，4 个只在晚方案命中。干预时间会改变控制效果，仍需学习何时提前。')
    add('')
    add('预警的约束也来自训练数据。在 288 秒报警的 9 个训练场景中，234 次干预有 198 次提高回报，却没有一次命中。现有回报能区分接近目标的程度，学习器仍缺少更早成功的样本。最早动作时间由实验设计限定，单纯加深网络无法选择动作库之外的开局方案。')
    add('')
    add('## 4　为什么更换思路')
    add('')
    add('本轮之前的 P0 同种子实验修改了开局网络与修正网络的输出。训练命中从 96 增至 99，内部验证从 37 降至 36，开发集 101 例保持不变，新增和损失各 3 例。仅改开局得到 103 例。新实验继续以原 ARS 为基准。')
    add('')
    add('**第一处限制在选形。** 在原 ARS 的 8 个短缺超过 10 km 的开发任务中，408–792 秒的 264 个请求已全部落到最低档。aero.py 的 generate 比较每个构型满足同一升力时的名义阻力，truth.py 的 coefficients 还用各自攻角上的参考构型阻力计算模型失配。这一项随构型对应的攻角而变，因此最低档未必给出失配模型下阻力最小的构型。')
    add('')
    add('在最低档试用名义阻力与参考构型同攻角阻力的加权和，参考权重从 0.10、0.25、0.50 中选。30 个静态工况按仿真失配公式事后核算，原六档中逐工况取最优相对原最低档平均减阻 0.18%，参考权重 0.25 时为 13.10%。受已知仿真结构启发，策略没有从数据中独立发现失配规律。静态值不能换算成航程或成功率。')
    add('')
    add('**第二处限制在反馈时机。** chain.py 的预测保持当前升力指令并假定后续最低档，实际策略会继续反馈。使用 120 条训练基线的可观测量做分时刻岭回归，预报原策略继续执行的终点偏差。按完整场景五折交叉拟合的首次预警识别出 24 次失败中的 23 次，另有 5 次误报。该五折只衡量预警，原 ARS 骨干见过这些场景。')
    add('')
    add('**第三处限制在动作数据。** 实际训练中 25 个预警状态各跑 26 个干预方案。650 次完整仿真产生 435 个正、81 个负、134 个零回报差。按执行状态序列和任务去重后有 472 条不同轨迹，524 次改变了源或目标构型序列。只记录实际评估的动作，用相同预警时间的最多 5 个训练近邻估计回报改善，超过 0.015 才接管。训练 105 个命中包含样本自身；仅对选择器去掉自身而保持预警器不变，也为 105 个。该方法属于单步反事实策略改进，尚未做多轮强化学习。')
    add('')
    add('## 5　下一项可证伪的试验')
    add('')
    add('先在训练面板补齐从起飞到 192 秒的动作对照，先比较原规则、开局选形、延后选形和缩短或延长窗口。原来成功和失败的任务都要保留，尤其统计提前介入是否损失原成功案例。训练只使用当前可观测量，不能拿事后成功的任务编号作为在线规则。')
    add('')
    add('锁定一个允许提前介入且能拒绝不确定干预的选择器，与固定时机方案和原 ARS 同条件比较。当前开发集已用于诊断，下一轮应另设未见目标与扰动，并让部分相同目标配多个扰动。只有独立场景的配对净增可复现且安全指标不退化，才能支持泛化结论。')
    add('')
    add('## 6　复核与计算记录')
    add('')
    add('任务沿用 2225–2275 km 与 1400–1500 m/s，飞满 1200 s，航程误差不超过 5 km、末速误差不超过 25 m/s。L2 扰动、2091 个构型、8 秒过渡和指令锁定、代理与后置校正、3 秒认证执行、0.1 秒审计保留。按本轮 Center17 配置，真实 OCP 备用和 30 秒前视均关闭。')
    add('')
    add('作业 39772933 于预检因元组与列表不等退出，32 秒，未飞行。修正序列化后，39772946 运行 11 分 38 秒，共 1954 条。训练动作和指定诊断有效，首次统一策略查询错误地用浮点字符串查整数时刻，未介入。该批 final、reload 保留并作废。39773088 在前一作业释放后运行 3 分 50 秒，完整重跑 443 条。两批均使用 96 个工作进程，已结束。')
    add('')
    add('最终成绩只读取 output/fixed。修复前后骨干、预警模型和完整收益表逐值一致。修复版本 25 个训练预警的选择与离线调用逐个相同。对 120 条训练重放和 3 条重新加载的执行序列核对通过。归档另含本机 8 次追加和 1 次对照。训练、开发和追加数据分别保存。')
    add('')
    add('源代码位于 relay17。policy.py 负责选形与时刻查询，predictor.py 拟合预警器，search.py 保存训练规则，repair.py 重放冻结策略，witness.py 核对逐任务命中轨迹。独立核验执行 python relay17/offline_check.py Relay17_verified.zip。原始物理仿真和大型模型依赖保留在原项目。')
    doc='\n'.join(a)+'\n';put(R/'实验总结.md',doc)
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Center17 · 任务可达性与配对验证</title><style>body{max-width:1050px;padding:1.7rem 4%;margin:auto;font:16px/1.85 "Microsoft YaHei",sans-serif;color:#203852}h1,h2{line-height:1.5;color:#133e62}h2{border-top:1px solid #d4e1ee;padding-top:1em;margin-top:2em}strong{color:#00706a}table{width:100%;border-collapse:collapse;font-size:.92em}td,th{padding:.45em .6em;border-bottom:1px solid #dfe7ed;text-align:center}th{background:#204465;color:white}tr:nth-child(odd) td{background:#f2f7fa}img{display:block;max-width:100%;margin:1.7em auto}div{overflow:auto}a{color:#075877}p{margin:1.1em 0}@media print{table,img,tr{break-inside:avoid}h2,h3{break-after:avoid}}</style><body>']
    tab=False
    for s in a:
        if tab and not s.startswith('|'):page.append('</table></div>');tab=False
        if s.startswith('|'):
            if s.startswith('|---'):continue
            td='td' if tab else 'th'
            if not tab:page.append('<div><table>');tab=True
            page.append('<tr>'+''.join(f'<{td}>'+html.escape(k)+f'</{td}>'for k in s.strip('|').split('|'))+'</tr>');continue
        if s.startswith('!['):page.append('<img alt="对照结果" src="'+s.split('(')[-1][:-1]+'">');continue
        if not s:continue
        n=len(s)-len(s.lstrip('#'));tag='h'+str(n) if n else 'p'
        line=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',html.escape(s[n:].strip()))
        page.append(f'<{tag}>{line}</{tag}>')
    page.append('</body></html>');put(R/'实验总结.html','\n'.join(page))
if __name__=='__main__':main()
