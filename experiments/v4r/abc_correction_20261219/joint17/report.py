"""Readable evidence report. No fitting or running policies."""
from .protocol import *
from .panels import rows
import base64,html,re
def html_version(md):
    def inline(v):
        return re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',html.escape(v))
    blocks=[];table=False
    for line in md.splitlines()+['']:
        s=line.strip()
        if table and not s.startswith('|'):
            blocks.append('</tbody></table></div>');table=False
        if not s:continue
        if s.startswith('|'):
            if s.startswith('|---'):continue
            tag='td' if table else 'th'
            if not table:blocks.append('<div class="tab"><table><thead>')
            blocks.append('<tr>'+''.join(f'<{tag}>{inline(x.strip())}</{tag}>'for x in s[1:-1].split('|'))+'</tr>')
            if not table:blocks.append('</thead><tbody>');table=True
        elif s.startswith('!['):
            alt,fn=s[2:-1].split('](')
            uri=base64.b64encode((ROOT/fn).read_bytes()).decode()
            blocks.append(f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{uri}"></figure>')
        elif s.startswith('#'):
            a,b=s.split(' ',1);tag='h'+str(len(a))
            blocks.append(f'<{tag}>{inline(b)}</{tag}>')
        else:blocks.append('<p>'+inline(s)+'</p>')
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Center17 修正网络试验</title>
<style>
body{margin:0;background:#eef3f6;color:#223646;font:16px/1.78 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1040px;margin:28px auto;padding:35px 5%;background:white;border-top:7px solid #136d78}
h1,h2{line-height:1.4;color:#163c5b;letter-spacing:.015em}h1{font-size:1.86rem}h2{font-size:1.28rem;margin:2.2em 0 .7em;padding:.4em 0;border-bottom:1px solid #aac1ce}
main>p:first-of-type{border-left:5px solid #146c73;background:#eef6f6;padding:14px 20px}
strong{color:#076962}p{margin:.85em 0}figure{margin:22px 0}img{width:100%;height:auto}
.tab{overflow-x:auto;margin:1.1em 0}table{border-collapse:collapse;min-width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px 11px;text-align:right;border-bottom:1px solid #d5e1e6}th{background:#1a4362;color:white}
td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f1f6f8}
@media print{body{background:white;font-size:10.5pt}main{margin:0;padding:0;border:0}
table{font-size:8.5pt}td,th{padding:4px}figure,.tab{break-inside:avoid}h1,h2{break-after:avoid}}
</style></head><body><main>"""+'\n'.join(blocks)+'</main></body></html>'
def frac(q):
    return f"{q['hit']}/{q['n']}（{q['rate']:.1%}）"
def interval(r):
    l,h=r['ci95'][0]
    return f"[{l*100:+.2f}, {h*100:+.2f}]"
def codes(a):
    return '、'.join(str(k)[-3:] for k in a) if a else '无'
def line(label,stats,base=False):
    q=stats['base' if base else 'candidate']
    v='—' if base else f"{stats['gains']} / {stats['losses']}"
    ci='—' if base else interval(stats)
    p='—' if base else f"{stats['mcnemar_exact']:.3f}"
    return (f"| {label} | {frac(q)} | {v} | {ci} | {p} | {q['mean_G']:.4f} | "
            f"{q['range_mae_completed_km']:.2f} | {q['speed_mae_completed_mps']:.2f} | "
            f"{q['switches']/q['n']:.2f} |")
HEAD="""| 方案 | 命中 | 新增 / 丢失 | 差值区间（百分点） | p | 平均回报 | 航程 MAE | 末速 MAE | 平均切换 |
|---|---|---|---|---|---|---|---|---|"""
def build():
    reports={s:[read(ROOT/(p+s+'_report.json'))for p in ('','control_','consensus_')]for s in ('hold','dev')}
    r=read(ROOT/'replication_report.json');sp=read(ROOT/'summary.json')
    s=read(ROOT/'secondary_report.json')
    main,control,consensus=reports['dev'];duration=read(ROOT/'duration_report.json')
    A=read(ROOT/'authority.json');audit=read(ROOT/'pair_audit.json');timegroups=read(ROOT/'timing_summary.json')
    out=read(ROOT/'oof_diagnostic.json');release=read(ROOT/'release.json')
    check(not release['promotion'] and not release['test_access'] and r['final_test'] is False,'decision mismatch')
    check((control['before'],control['after'],main['after'],len(control['recovered']))==(98,102,98,4),'report facts changed')
    check(r['binding']==digest(read(ROOT/'replication_design.json')) and r['n']==120,'new panel')
    check(audit['overall']['n']==3364 and A['miss']['witness']==5 and A['far_short']['n']==15,'historical facts changed')
    n=s['physical']+sum(x['physical'] for v in reports.values()for x in v)+r['physical']+duration['physical']+audit['overall']['physical']
    fail=s['failures']+sum(x['failures'] for v in reports.values()for x in v)+r['failures']+duration['failed']+audit['overall']['failed']
    lines=[];add=lines.append
    add('# 乘波体修正网络退步与反事实优势学习实验')
    add(f"**保留 v15。** 直接学习回报差的网络在原开发集由 98/120 提到 102/120，在 40 例内部验证上仍为 35/40。冻结后另抽的 120 个新任务中，v15 命中 {r['before']} 个，直接优势网络命中 {r['after']} 个。直接优势网络没有满足原定两组均改善的条件。历代修正中位数在内部验证和开发分别达到 36/40 和 102/120，新抽样中为 {s['after']}/120。后者为独立诊断方案，未替换默认策略，未访问正式测试集。")
    add('## 1　同一任务和扰动下的完整飞行')
    add('每组按同一个目标和同一个 L2 扰动场配对。航程和末速分别在 2225 至 2275 km 和 1400 至 1500 m/s 独立均匀抽样。任务时长 1200 s，航程容差 ±5 km，末速容差 ±25 m/s，完整飞完且满足原约束才计命中。表中 MAE 为完整飞行的平均绝对误差，单位依次为 km 和 m/s。所有失败均保留在命中率分母。')
    for panel,label in [('dev','开发集'),('hold','内部验证集')]:
        v=reports[panel]
        add('### '+label)
        add(HEAD);add(line('v15',v[0],True))
        for method,q in zip(('联合优势网络','直接优势网络','历代修正中位数'),v):add(line(method,q))
        add(f"联合与直接优势网络分别出手 {v[0]['interventions']}、{v[1]['interventions']} 次。历代修正中位数方案有 {v[2]['interventions']} 个任务改变了离散指令。")
    add('![两组配对复飞](paired.png)')
    add('### 新抽样复核')
    add(HEAD);add(line('v15',r,True));add(line('直接优势网络',r))
    add(line('历代修正中位数（补充）',s))
    add(f"首次开发结果出来后，单独冻结复核清单并运行新抽样的两组共 240 架次。新网络干预 {r['interventions']} 次，净增 {r['after']-r['before']:+d} 个命中，平均回报差 {r['delta_G']:+.5f}，95% 配对区间 [{r['ci95'][1][0]:+.5f}, {r['ci95'][1][1]:+.5f}]。完整的新增与丢失任务编号见 replication_pairs.csv。")
    add('新抽样复核使用与原 280 个任务无交集的目标与 L2 场景种子。目标由 PCG64 的第四条数据流生成，场景种子为 45315000 至 45315119。原定比较限定为直接优势网络与 v15，不重新选模、不合并分母。它能检查同分布复现性，不能证明跨目标范围或跨训练种子的稳定性。')
    fresh=rows(ROOT/'replication_pairs.csv')
    remain=[t for t in fresh if t['new']=='False']
    short=sum(float(z['dD1'])< -10. for z in remain)
    check(len(remain)==21 and short==15 and r['lost']==[] and r['recovered']==[45315039,45315056],'replication counts')
    add('直接优势网络在新面板从 97/120 提到 99/120，净增 1.67 个百分点，双侧精确检验 p=0.500。两次恢复都在航程容差附近。039 在 96 s 将 w 从 0.2 调到 0.4，航程误差从 −6.303 km 变为 −4.079 km。056 在 804 s 将 w 从 0.4 调到 0.2，航程误差从 +5.258 km 变为 +4.120 km。两次调节方向相反。')
    add('直接优势方案剩下 21 例，9 例仅航程超差、3 例仅末速超差、9 例两项同时超差。15 例少飞超过 10 km。若只解决另外 6 例，最多为 105/120（87.5%）。即使不丢失已有命中，要达到 108/120（90%），仍需至少恢复 3 例大幅飞短任务。这个推算只适用于当前新抽样清单。')
    d=s['median_minus_direct']
    add(f"在原始开发集两个方案同为 102/120 后，另行固定补充比较。在新复核的同一清单上加跑 120 条历代修正中位数轨迹，复用相同 v15 基准。相对直接优势网络，中位数方案新增 {d['gains']} 次命中，丢失 {d['losses']} 次，净变化 {d['net']:+d}，平均回报差 {d['G']:+.5f}。以主复核和补充复核分别报告，不根据此结果再调整策略。")
    add('### 统计解释')
    add('区间取 20,000 次配对重采样的百分位数，重采样单位为一整个目标和扰动组合。p 为双侧精确 McNemar 检验值。开发集直接优势网络有 4 对改善、0 对恶化，百分位区间虽为正，只有 4 个不一致对，精确检验 p=0.125。内部验证两组全无成败变化时，重采样区间会退化为零宽，不能证明严格等效。开发集历史上多次用于诊断，多个探索性比较未校正，不主张统计显著性。')
    add('## 2　原修正网络为什么会退步')
    add('原拟合在同一批 120 个训练任务上反复聚合。15 代得到 43,198 条合格的修正监督记录。训练以模仿教师输出为目标。教师建议接近、选到相同离散动作、整条任务成功，三个条件不等价。')
    add('历史内部验证的 14,400 条固定输入上，v14 到 v15 的教师均方误差从 0.0021743 降到 0.0021630，却有 511 次请求跨档。其中 499 次的新输出与分界相距不超过 0.02。只换归一化参数有 11 次跨档，只换权重有 514 次，两者有交互，不能相加。固定训练数据与种子，仅打乱样本次序也出现 345 和 432 次跨档。这个对照说明档位敏感，无法给每次任务失败分摊归因。')
    add('此前退步的 8 个开发任务都曾被旧学生命中。只换回旧初始计划，8 个均未恢复。保留 v15 初始计划、逐例换回各自曾命中的旧修正网络，8 个全部恢复。这是利用历史成功轨迹的事后归因，部署时无法预知每个任务该用哪一代。')
    add(f"因此本次加测一条统一规则。初始计划沿用 v15，之后用 v11 至 v15 各自归一化，从同一当前状态、同一前次计划计算有界修正，取六个输出的逐分量中位数。开发集上，相对同状态 v15 输出，有 {consensus['changes']}/{consensus['cycles']} 个修正点的当期请求跨档，其中 {consensus['near']} 个靠近分界。实际新增命中 {consensus['gains']}，丢失 {consensus['losses']}。五代模型都来自同一训练种子。")
    add('## 3　这次改了什么')
    add('原策略保持可用。新模块在 96、576、768、960、1104 s 比较保留、单独调整动压比参考 r、单独移动相邻阻力档位 w 和联合调整。在阶段切换后的 408、804 s 额外考察将新指令向前一时刻的请求靠近一级、持续 12 s 的动作。每条任务最多采用一次临时修正，之后按真实新状态交回 v15。')
    add('r 的改变量为 ±0.06，受原始计划范围和相邻计划增量限制，每 12 s 重做原限幅后反馈生成升力请求。w 每次只移动一级，即 0.2。联合候选默认向低阻侧移动一级，最低档时改向高阻侧。干预最多 48 s，768 s 的干预在 804 s 前结束，只有 36 s。w=0 仍允许在等升力条件下选择低阻构型。实际构型由原选形和认证链决定。')
    add('训练从同一父状态分支，完整重算后续飞行。主标签用候选与父轨迹原任务回报之差。每个场景等权，再在场景内按时刻和候选等权。修正层按场景分五折，折内拟合归一化，使用五成员集成，比较均值减一个成员标准差的评分。网络输入不使用真实未来扰动和终点。')
    add('主方案联合拟合回报差、父任务未命中、命中变化和终点差等目标。训练折外没有合格阈值，按预设保守阈值 0.08 和风险分 0.4 诊断。直接优势对照保留回报差与同状态相对损失，去掉辅助损失和风险门槛，按训练折外选取阈值 0.02。两者同时改变了学习目标和出手条件，不能将差异单独归因给某一项。')
    add('## 4　动作能否改变结果')
    add('重放 120 条完整父轨迹，生成 3,364 条真实认证反事实续飞，并核对 3 条无干预重放，其中一条处于 8 s 变构过渡。3,221 条在干预期间改变了认证升力或构型。122 条回报增加，2,702 条不变，540 条降低。19 条将未命中变为命中，81 条反向变化。零回报差仍可能对应不同终点。')
    add('| 时刻 / s | 有候选的任务 | 续飞条数 | 有动作可救回的任务 | 有动作会丢失的任务 |\n|---|---|---|---|---|')
    for t,v in timegroups['by_time'].items():
        add(f"| {t} | {v['n_cases']} | {v['n_pairs']} | {v['n_rescue']} | {v['n_loss']} |")
    add('不同时刻的任务有重叠。按任务去重，仅 020、070 两个训练任务至少有一次救回，另有 22 个成功任务会被部分动作破坏。允许事后知道全部结果、每条任务只选一个候选或保持时，训练集最多由 95/120 变成 97/120。该数字只描述已测动作集合。')
    add('### 25 个训练未命中任务')
    add('9 例仅航程超差，4 例仅末速超差，12 例两项都超差。21 个航程超差任务全部飞短。检查教师、v1 至 v14 的原始飞行后，5 个有历史成功证据，其中 007、046、085 仍未被本轮短时动作救回。另 20 个没有从这些记录中找到命中轨迹。')
    add('航程短缺超过 10 km 的 15 个任务，短缺中位数 31.16 km。对每个任务取已测动作中最大增程量，再取中位数，仅 0.45 km。此前没有触发相邻档位网络的 7 个低阻飞短任务，176 条续飞均未命中，短缺中位数 34.19 km，最大增程量的中位数为 0.17 km。撤销 804 s 短暂升档也没有恢复这些任务。没有找到成功轨迹不构成物理不可达的证明。')
    add('![训练任务逐例终点](authority.png)')
    add('每一行是一个训练任务，编号取种子末三位。两个图中的绿色点代表同一条候选飞行的两项误差均合格。两列中的灰点不能任意组合。')
    add('![干预时刻与任务覆盖](timing_coverage.png)')
    add('### 训练折外能否选对')
    add('| 选择器 | 出手数 | 回报正 / 零 / 负 | 救回 / 丢失 | 平均回报差 | 19 条救回动作中超过评分门槛 |\n|---|---|---|---|---|---|')
    for key,label in [('nets','联合优势网络'),('control','直接优势网络'),('ridge','岭回归')]:
        z=out[key]
        add(f"| {label} | {z['chosen']} | {z['positive']} / {z['zero']} / {z['negative']} | {z['lifted']} / {z['lost']} | {z['G']:+.5f} | {z['changed_hits']['exceeds']} |")
    add('19 条救回动作来自两个独立训练任务，其中 15 条出自同一任务。主网络没有一条救回动作的保守评分超过阈值。直接优势网络有 2 条超过阈值，实际选中 1 条。仅放宽风险门槛无法修复主网络的漏判。上述分折只隔离新增修正层，v15 已经接触过训练面板，阈值也用这些折外分数选取。')
    add('### 延长动作持续时间')
    add('训练集全部 25 个未命中任务，按目标航程和速度归一化距离各匹配一个不同的成功任务。每项相对动作从 96 s 开始，每 48 s 在新状态重算，连续尝试四次，遇到不可用动作就保持该周期。50 个任务的四种动作方案合计 200 次完整仿真，各自前 144 s 与既有单周期对照逐项核对。')
    add('| 动作 | 单周期救回 / 丢失 | 四周期救回 / 丢失 | 单周期平均回报差 | 四周期平均回报差 |\n|---|---|---|---|---|')
    for tag,z in duration['families'].items():
        a=z['hit_gains'];b=z['hit_losses']
        add(f"| {tag} | {len(a['single'])} / {len(b['single'])} | {len(a['repeated'])} / {len(b['repeated'])} | {z['one_mean_delta']:+.5f} | {z['four_mean_delta']:+.5f} |")
    add(f"按四周期动作的任务并集去重，有 {len(duration['hit_gains']['repeated'])} 个任务能救回，{len(duration['hit_losses']['repeated'])} 个成功任务会被部分动作破坏。相对前述全部短时动作，新发现的可救回任务为 {codes(duration['additional'])}。15 个大幅飞短任务中有 {len(duration['long_short'])} 个被救回，7 个低阻任务中有 {len(duration['low7'])} 个。持续升一档能救回 4 例又丢失 4 例，平均回报下降 0.216。该面板刻意包含一半原失败任务，不用于估计总体成功率。")
    add('## 5　原开发集逐例复核')
    add('| 方案 | 长期未中 12 例救回 | 曾成功后退步的 8 例救回 | 其余 2 例救回 | 原 98 例丢失 |\n|---|---|---|---|---|')
    for name,m in [('联合优势网络','main'),('直接优势网络','direct'),('历代修正中位数','median')]:
        gr=sp['dev']['groups'][m]
        add(f"| {name} | {codes(gr['long12']['gained'])} | {codes(gr['regressed8']['gained'])} | {codes(gr['other_miss']['gained'])} | {codes(gr['hit']['lost'])} |")
    add('这里的编号为开发集种子末三位，与训练集同尾号无关。旧分组由既有 12 例长期未命中和 8 例退步任务清单确定，单独保留其余 2 例。')
    add('### 直接优势网络新增的 4 个命中')
    add('| 任务 | 时刻 / s | 请求 w | 动压比参考变化 | 航程误差变化 / km | 末速误差变化 / (m/s) |\n|---|---|---|---|---|---|')
    for z in rows(ROOT/'control_dev_pairs.csv'):
        if z['delta_hit']!='1':continue
        ev=unpack(ROOT/'control_dev'/(z['k']+'.json.gz'))
        evt=ev['events'][-1]['state']['obs'];a=ev['chosen'];w=evt['requested_w']
        add(f"| {z['k'][-3:]} | {z['t']} | {w:.1f} → {w+a['dw']*.2:.1f} | {a['r']-evt['r']:+.2f} | {float(z['dD0']):+.3f} → {float(z['dD1']):+.3f} | {float(z['dV0']):+.2f} → {float(z['dV1']):+.2f} |")
    add('其中 018 仅比航程容差线多留约 15 m。027 和 107 是短时提高阻力请求后航程反而增加的案例，后续实际状态及控制随之改变。不能将这两例解释成普遍的增阻增程规律。主网络也恢复了 107，但在 576 s 干预任务 016 后，其航程误差从 −3.923 km 变成 −5.509 km，抵消了新增命中。')
    add('## 6　适用范围与复核')
    add('在同一台本机上用 6 个并行进程计算，未申请计费云资源。训练阶段 120 条父飞行加 3,364 条干预续飞的主任务队列耗时约 2 小时 27 分钟。主候选完成内部验证和开发复飞约 17 分钟。新抽样的 120 对基准与直接优势网络共 240 次完整仿真，耗时约 23 分钟。以上为各队列实测墙钟时间，补充实验另计。')
    add('13 项单元检查、5 项主实验结果核验和 7 项补充检查通过。两个学习方案的 320 条复飞记录另按逐文件 SHA-256、候选、离散指令、限幅、连续执行记录、回报与配对统计复核。持续时间、中位数与新抽样分别重读原始记录核查。估计器和预测器的全部内部状态没有逐步持久化，无法单凭归档对每个内部变量逐位复算。')
    add(f"短时续飞、两组优势网络、历代中位数、持续时间试验和新面板的候选飞行共记录 {fail} 次提前失败，{n} 次真实物理越限。另抽复核的 v15 基准完整飞行 {r['base']['completed']}/120。所有原任务、约束和成功阈值保持不变，沿用中心区原配置的真实备用 OCP 关闭、30 s 前视关闭，保留代理、后置校正、独立审计、2,091 构型和 8 s 变构锁定。")
    add('历代中位数方案在原两组的配对命中、平均回报和安全性检查上均达标，但它是补充复测的对照，未纳入主优势网络的采纳协议。各报告的 admit 只是各组单独的判定，最终上线以 release.json 为准。')
    add('五个拟合种子为 17、23、31、41、53，属于一个集成。基础策略只有一个训练种子。结论限于冻结 v15 上的一次反事实策略改进及其诊断，尚无多轮强化学习稳定提高的证据。')
    add('建议把短缺 10 km 以上的任务与边界任务分开报告，评价分母仍保留全部案例。前者优先在训练集寻找具有足够增程幅度的全程计划，并报告安全裕度。后者保留相邻档位与升力联合动作，新增覆盖不同目标和扰动的成败翻转对照，先看独立任务数量再看分支数量。在新训练前固定采用规则，避免用开发集反复调门槛。')
    add('冻结基准、权重、训练五折、配对后缀与原始复飞均已保存。summary_dev.csv、summary_hold.csv 和 replication_pairs.csv 可逐例查询。authority.csv 记录短时修正余量，duration_pairs.csv 记录持续时间，release.json 给出正式采纳决定。复现入口和依赖见 joint17/README_ZH.md。')
    md='\n\n'.join(lines).replace('|\n\n|','|\n|')+'\n'
    (ROOT/'实验报告.md').write_text(md,encoding='utf8')
    (ROOT/'实验报告.html').write_text(html_version(md),encoding='utf8')
    print('report',len(md),'chars')
if __name__=='__main__':build()
