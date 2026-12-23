"""Generate a self-contained Chinese report from the sealed ARS17 simulations."""
import json, math, csv, os, hashlib
from datetime import datetime
from pathlib import Path
from html import escape
from .verify_pairs import digest, require, read

ROOT=Path(os.environ['ARS17_ROOT']).resolve()
names={'dev':'开发集','hold':'内部验证集','fit':'拟合集'}
z={'HIT':'命中','RANGE':'航程超差','SPEED':'速度超差','BOTH':'两项超差','CERTIFICATION_REJECTED':'认证拒绝',
   'PHYSICAL_CONSTRAINT_VIOLATION':'物理越限','EXECUTION_REJECTED':'执行拒绝','AERODYNAMIC_MODEL_DOMAIN_EXIT':'气动域退出'}
def ci(vals,scale=1,digits=3):
    return '～'.join(f'{x*scale:+.{digits}f}' for x in vals)
def rate(m):
    return f"{m['hit']}/{m['n']}（{100*m['rate']:.1f}%）"
def wall(s):
    sec=round(s)
    return f'{sec//3600} 小时 {sec//60%60} 分 {sec%60} 秒'
def put(filename,content):
    dest=ROOT/filename
    data=content.encode('utf-8')
    if dest.exists():require(data==dest.read_bytes(),'report differs')
    else:dest.write_bytes(data)
def timeline():
    if (ROOT/'platform.json').exists():
        tm=ROOT/'training'
        stamps=[(tm/f).stat().st_mtime for f in ('protocol.json','fit_baseline.json','frozen.json')]
        dt=read(ROOT/'done.json')['elapsed']
        return dict(events=[datetime.fromtimestamp(t).isoformat(timespec='seconds') for t in stamps],
                    durations=[stamps[1]-stamps[0],stamps[2]-stamps[1],dt],wall_s=stamps[2]-stamps[0]+dt)
    files=['protocol.json','fit_baseline.json','frozen.json','release.json']
    times=[(ROOT/f).stat().st_mtime for f in files]
    require(times==sorted(times),'invalid timeline')
    return dict(events={f:datetime.fromtimestamp(t).isoformat(timespec='seconds')for f,t in zip(files,times)},
                durations=[y-x for x,y in zip(times,times[1:])],wall_s=times[3]-times[0])
def scope():
    audit=json.loads((ROOT/'audit.log').read_text(encoding='utf-8-sig'))
    diag=read(ROOT/'diagnostics.json')
    ok=read(ROOT/'release.json')
    require(diag['evaluation']==digest(ok) and audit['verified'] and audit['final']==ok['policy'],'run identity')
    require(ok['official_test_used'] is ok['replaced_parent'] is False,'unexpected test or deployment')
    sets={};rows={}
    for s in names:
        q=read(ROOT/(s+'_report.json'))
        r=next(v for v in audit['results']if v['split']==s)
        f=ROOT/(s+'_pairs.csv')
        require(digest(q)==ok['results'][s] and hashlib.sha256(f.read_bytes()).hexdigest()==q['table'],'archive drift')
        for old in ('v15','final'):
            v=q[old];u=r[old]
            require(v['hit']==u['hits'] and v['failed']==u['failures'] and v['physical']==u['violations']
                    and math.isclose(v['mean_G'],u['mean_G'],abs_tol=1.e-12),'mismatched independent check')
        require(q['pair']['gained']==r['gained'] and q['pair']['lost']==r['lost'] and
                len(q['pair']['new_failures'])==r['new_failures'] and
                len(q['pair']['new_violations'])==r['new_violations'],'mismatched discordant counts')
        sets[s]=q
        with f.open(encoding='utf-8-sig',newline='')as fh:rows[s]=list(csv.DictReader(fh))
    return sets,rows,ok,diag

def describe(q,rows,ok,dg,t):
    v=q['dev'];a=v['v15'];b=v['final'];p=v['pair']
    release='通过本轮初筛，仍需独立复核' if ok['passes_screen'] else '未通过本轮筛选，保留 v15'
    lines=['# 直接微调原修正网络的闭环结果','',f'**{release}。** 开发集原版命中 {rate(a)}，微调版命中 {rate(b)}。'
           f'原本失败后成功 {p["gained"]} 例，原本成功后失败 {p["lost"]} 例，净变化 {p["gained"]-p["lost"]:+d} 例。'
           f'平均回报由 {a["mean_G"]:.4f} 变为 {b["mean_G"]:.4f}。','',
           '本次只比较同一变构权限下的两份策略，未作固定构型对照。两组案例的目标和 L2 扰动逐一相同。内部验证集和开发集均为历史样本，正式测试集保持封闭。','',
           '## 配对结果','',
           '| 数据 | v15 命中 | 微调命中 | 救回 | 损失 | 同时未命中 | 原均值 G | 新均值 G | 通过筛选 |',
           '|---|---|---|---:|---:|---:|---:|---:|---|']
    for s,u in q.items():
        x,y,p=u['v15'],u['final'],u['pair']
        gate='仅诊断' if s=='fit' else ('是' if p['gate'] else '否')
        lines.append(f"| {names[s]} | {rate(x)} | {rate(y)} | {p['gained']} | {p['lost']} | {p['both_miss']} | {x['mean_G']:.4f} | {y['mean_G']:.4f} | {gate} |")
    lines +=['','两组外部评价各自要求命中数、平均 G 同时提高，且不能出现新增未正常完成或真实物理越限。未正常完成均保留在命中率与平均回报分母内。全程未替换原版。','',
             '| 数据 | 命中变化（百分点） | 配对 95% 区间 | 双侧精确 McNemar p | 平均 ΔG | 配对 95% 区间 |',
             '|---|---:|---|---:|---:|---|']
    for s,u in q.items():
        p=u['pair']
        lines.append(f"| {names[s]} | {100*p['hit_delta']:+.2f} | {ci(p['hit_delta_ci95'],100,2)} | {p['mcnemar_exact_two_sided']:.4f} | {p['mean_delta_G']:+.4f} | {ci(p['mean_delta_G_ci95'],1,4)} |")
    lines+=['','差值为微调减原策略。完整场景配对重采样 20000 次，报告百分位区间。若两版命中完全相同，重采样区间可退化为零。这不能证明总体完全等效。单种子无法估计重训波动。','',
            '## 终点和约束','',
            '| 数据 | 策略 | 正常完成 | 航程 MAE（km） | 末速 MAE（m/s） | 未正常完成 | 物理越限 | 次均切换 | 未命中原因 |',
            '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for s,u in q.items():
        for k in ('v15','final'):
            v=u[k]
            errors='、'.join(f'{z.get(w,w)} {n}'for w,n in v['episodes_by_miss_reason'].items())or '无'
            lines.append(f"| {names[s]} | {'v15' if k=='v15' else '微调'} | {v['completed']} | {v['range_mae_completed_km']:.3f} | {v['speed_mae_completed_mps']:.3f} | {v['failed']} | {v['physical']} | {v['switches']/v['n']:.2f} | {errors} |")
    lines+=['','误差均值只统计正常飞完的案例。真实物理越限是未正常完成中的一类。','',
            '## 改动是否传到执行层','',
            '| 数据 | 连续计划改变 | 离散请求改变 | 变构档位请求改变 | 实际构型序列改变 | 飞行记录完全相同 | 回报提高 / 不变 / 下降 |',
            '|---|---:|---:|---:|---:|---:|---|']
    for s,u in q.items():
        v=u['changed'];p=u['pair']
        lines+=[f"| {names[s]} | {v['first_plan_change_s']} | {v['first_request_change_s']} | {v['first_w_change_s']} | {v['first_geometry_change_s']} | {u['same_path']} | {p['G_up']} / {p['G_same']} / {p['G_down']} |"]
    lines+=['','构型差异按 3 s 执行记录中的来源与目标构型编号比较。仅序列长度不同也记为变化。轨迹相同指逐步记录相同，不比较墙钟计时。','',
            '### 开发集各类原始任务的变化','']
    for key,title in [('hit','原已命中'),('miss_short_gt10','原航程短缺超过 10 km 且正常完成'),('other_miss','其余原未命中')]:
        v=dg['panels']['dev']['groups'].get(key)
        if v:lines.append(f"- {title}共 {v['n']} 例，救回 {v['gained']} 例，损失 {v['lost']} 例，平均 ΔG 为 {v['mean_delta_G']:+.4f}。")
    lines+=['','## 学习过程','',
            '从种子 17 的 DAgger v15 检查点出发。原训练累计使用 1800 条训练飞行中的 44998 条合格计划，场景跨代重复。初始规划网络和已学习的阻力模型全程冻结。在线修正网络仅更新输出层 6 个偏置，分别对应三阶段动压比与变构请求的修正量。无需加载旧反事实网络或动作标签。','',
            '增强随机搜索每轮在同一批 12 个拟合集场景上评价 4 对参数扰动。分层后按原总体比例加权。取表现领先的两个方向，用正负两侧的完整飞行平均回报差确定更新。四轮使用 48 个不同场景。额外 72 个拟合场景参与过 v15 拟合和本轮基线分层，不作独立验证。','',
            '| 轮次 | 原命中 | 本轮更新后命中 | 加权 ΔG | 8 个扰动中好于原版 | 8 个扰动中差于原版 |',
            '|---|---:|---:|---:|---:|---:|']
    for v in dg['rounds']:
        lines.append(f"| {v['i']} | {v['hits_v15']}/12 | {v['hits_update']}/12 | {v['weighted_delta']:+.4f} | {v['probes_G_up']} | {v['probes_G_down']} |")
    lines+=['','各轮比较的场景不同。每轮在本轮训练场景上复飞，未根据表格选模。第 4 轮权重冻结后才进入配对评价。','',
            '| 最终模型在拟合集上的分组 | v15 | 微调 | 平均 ΔG |','|---|---|---|---:|']
    for k,h in q['fit']['strata'].items():
        lines.append(f"| {'直接参与方向搜索' if k=='searched' else '其余拟合样本'} | {rate(h['v15'])} | {rate(h['final'])} | {h['pair']['mean_delta_G']:+.4f} |")
    lines+=['','## 复核与代价','',
            '- 任务为 1200 s，目标在 2225～2275 km、1400～1500 m/s 内独立均匀抽取。命中要求满足原有约束并正常完成，航程、末速误差分别不超过 5 km 和 25 m/s。',
            '- 沿用 2091 构型、8 s 过渡、48 s 计划修正、12 s 动作、3 s 执行及 0.1 s 独立审计。真实 OCP 备用接管和 30 s 前视均关闭，保留后置校正与域外物理回退。',
            '- 6 个零改动复飞、3 个最终模型重载复飞逐步一致。独立核验器复算 280 对终点、收益、动作映射及前 48 s 一致性。首次请求前的升力初值未记录，从第二条请求开始核对升力递推。',
            f"- 本机 6 个进程。共 {dg['actual_launches']} 次飞行，其中 560 次用于配对比较，432 次用于直接搜索，9 次做复飞校验。累计飞行工作进程用时 {dg['worker_hours']:.2f} 小时。",
            f"- 从协议落盘到完成配对评价约 {wall(t['wall_s'])}。基线及复飞 {wall(t['durations'][0])}，方向搜索 {wall(t['durations'][1])}，冻结后复飞与评价 {wall(t['durations'][2])}。按本次输出文件落盘时间计算，包含调度和校验，未计原模型预训练。",
            f"- 直接搜索 432 条记录中，未正常完成 {432-dg['cost']['search']['completed']} 例，物理越限 {sum(r['physical']for r in dg['rounds'])} 例。",
            f"- 微调模型 SHA-256（模型内容）为 `{ok['policy']}`。原始偏置和逐项改动记录在 [frozen.json](frozen.json)。",'',
            '## 命中变化逐例核对','',
            '| 数据 | L2 种子 | 变化 | 原航程误差 km | 新航程误差 km | 原速度误差 m/s | 新速度误差 m/s | 首次执行分歧 s |',
            '|---|---|---|---:|---:|---:|---:|---:|']
    for s,h in rows.items():
        for r in h:
            if int(r['delta_hit'])==0:continue
            errs=' | '.join(f"{float(r[k+'_'+v]):+.3f}"for v in ('dD_km','dV_mps')for k in ('v15','final'))
            lines.append(f"| {names[s]} | {r['seed']} | {'救回' if int(r['delta_hit'])>0 else '损失'} | {errs} | {r['first_execution_change_s'] or '无'} |")
    if dg.get('cloud'):
        d=dg['cloud'];cross=d['cross']
        lines=[s for s in lines if not s.startswith(('- 本机 6 个','- 从协议落盘'))]
        lines+=['','## 云端执行和跨平台复核','',
                f"- 本机 6 进程完成原策略 120 条、零改动复飞 6 条和直接搜索 432 条。云端作业 {d['job']} 申请 96 核，共 {d['workers']} 个进程返回任务，完成原版与微调版各 280 条及重载复飞 3 条。两端合计 {dg['actual_launches']} 次，累计工作进程用时 {dg['worker_hours']:.2f} 小时。",
                f"- 本机基线 {wall(t['durations'][0])}，搜索 {wall(t['durations'][1])}，云端派发至复飞结束 {wall(t['durations'][2])}。合计计算阶段约 {wall(t['wall_s'])}，不含数据传输、排队、环境准备及原模型预训练。",
                f"- 在 120 个拟合任务上复核同一 v15。本机命中 {cross['local_hits']} 例，云端命中 {cross['cloud_hits']} 例，结局分类变化 {cross['classification_changes']} 例，离散请求全序列相同 {cross['same_actions']} 例，逐步记录完全相同 {cross['same_steps']} 例。最大航程差 {cross['max_abs_range_km']:.6g} km，最大末速差 {cross['max_abs_speed_mps']:.6g} m/s。",
                '- 两版最终指标均来自同一云端作业。单独保留 [平台对照](platform_delta.csv)。本次按用户要求在搜索中途变更评价平台，原定分组、模型选择、命中判据和筛选门槛未改变。']
    lines+=['','逐例完整记录包含全部未命中案例，见 [开发集](dev_pairs.csv)、[内部验证集](hold_pairs.csv)、[拟合集](fit_pairs.csv)。',
            '首次执行分歧按认证升力、构型来源或目标、提交状态首次不同的时间记录。误差方向为实际值减目标值。','']
    return '\n'.join(lines)

def view(q,rows,ok,dg):
    # Static SVG charts plus a local filter. Includes all cases, without network resources.
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>v15 修正网络直接搜索对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#193450;font:16px/1.65 "Microsoft YaHei",sans-serif}
main{max-width:1140px;margin:auto;padding:30px 26px}h1{font-size:30px;line-height:1.3;margin:6px 0 13px}
h2{font-size:20px;margin:0 0 8px}h3{margin:0 0 6px;font-size:17px}p{margin:7px 0}small{color:#4b6577}
section{background:white;border:1px solid #dde7ec;margin:18px 0;padding:18px;border-radius:8px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}
.bar{height:10px;background:#f1f4f7;margin:5px 0 10px}
.bar i{height:100%;display:block}b{font-weight:600}.sub{font-size:14px;color:#476175}
a{color:#17657c;text-decoration:none}button,select{color:#173956;border:1px solid #a3b9c8;padding:6px 12px;font-size:15px;background:white;border-radius:5px}
select{margin:6px 8px 12px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
td,th{padding:7px 10px;text-align:right;border-bottom:1px solid #e3edf2}th{position:sticky;top:0;background:#e9f2f7;font-weight:500}
.pos{color:#057b73}.neg{color:#ad4f2e}.scroller{overflow:auto;max-height:490px}
@media(max-width:760px){main{padding:12px}section{padding:12px}.grid{grid-template-columns:1fr}h1{font-size:24px}}
@media print{body{background:white}section{break-inside:avoid}select{display:none}.scroller{overflow:visible;max-height:none}}
</style><main><small>Center17　/　种子 17　/　L2　/　允许变构</small>
<h1>直接微调修正网络能否提高命中率？</h1>"""
    dev=q['dev'];p=dev['pair']
    html+=f"""<p><b>{'通过初筛，需独立复核' if ok['passes_screen']else '未通过筛选，保留 v15'}</b>。开发集救回 {p['gained']} 例，损失 {p['lost']} 例，净变化 {p['gained']-p['lost']:+d} 例。平均回报变化 {p['mean_delta_G']:+.4f}。</p>
<p class="sub">冻结初始规划网络与阻力模型，只调整原修正网络的 6 个输出偏置。每次从起点运行完整任务，按回报直接搜索，不依赖反事实优势标签。结果来自历史样本，正式测试集未启用。</p>
<section><h2>同一批目标与扰动下的命中率</h2><div class="grid">"""
    for s,r in q.items():
        u=r['pair']
        html+=f'<div><h3>{names[s]}　{u["n"]} 例</h3>'
        for m,color,title in [('v15','#667f95','原版'),('final','#137b85','微调')]:
            html+=f'<div>{title}　{rate(r[m])}</div><div class="bar"><i style="background:{color};width:{r[m]["rate"]*100:.5f}%"></i></div>'
        html+=f"""<div class="sub">救回 {u['gained']}　损失 {u['lost']}　均未命中 {u['both_miss']}<br>
差值 {100*u['hit_delta']:+.2f} 个百分点<br>95% 区间 {ci(u['hit_delta_ci95'],100,2)} 个百分点</div></div>"""
    html+='</div><p class="sub">各条以 100% 为满刻度。差值为微调减原版，区间按完整配对任务重采样。若两版逐例命中相同，退化区间不能证明总体等效。</p></section>'
    html+='<section><h2>命中变化与实际控制</h2><div class="scroller"><table><tr><th>分组</th><th>请求改变</th><th>构型序列改变</th><th>逐步记录相同</th><th>G 提高</th><th>G 下降</th><th>新增失败</th><th>新增越限</th></tr>'
    for s,r in q.items():
        h=r['changed'];u=r['pair']
        html+='<tr>'+''.join('<td>'+str(x)+'</td>' for x in [names[s],h['first_request_change_s'],h['first_geometry_change_s'],r['same_path'],u['G_up'],u['G_down'],len(u['new_failures']),len(u['new_violations'])])+'</tr>'
    html+='</table></div><p class="sub">新增失败指原可飞完、改动后未能正常结束的案例。命中须正常飞完 1200 s，无物理越限，且航程与速度误差分别在 ±5 km 和 ±25 m/s 内。</p></section>'
    html+="""<section><h2>逐例核对</h2><select id="panel" aria-label="分组"><option value="dev">开发集</option><option value="hold">内部验证集</option><option value="fit">拟合集</option></select><select id="filter" aria-label="筛选"><option value="change">命中变化</option><option value="all">全部任务</option><option value="gain">救回</option><option value="lost">损失</option><option value="miss">两版均未命中</option></select><b id="total"></b><div class="scroller"><table><thead><tr>
<th>L2 种子</th><th>v15</th><th>微调</th><th>ΔG</th><th>原 ΔS</th><th>新 ΔS</th><th>原 ΔV</th><th>新 ΔV</th><th>首次执行分歧</th></tr></thead><tbody>"""
    for s,batch in rows.items():
        for r in batch:
            kind={'1':'gain','-1':'lost'}.get(r['delta_hit'],'miss' if r['v15_hit']=='False' else 'hit')
            css={'gain':'pos','lost':'neg'}.get(kind,'')
            vals=[r['seed'],z.get(r['v15_reason'],r['v15_reason']),z.get(r['final_reason'],r['final_reason']),f"{float(r['delta_G']):+.4f}"]
            vals.extend(f"{float(r[k+'_'+name]):+.2f}"for name in ('dD_km','dV_mps')for k in ('v15','final'))
            vals.append(r['first_execution_change_s'] or '—')
            html+=f'<tr class="{css}" data-panel="{s}" data-kind="{kind}">'+''.join('<td>'+escape(val)+'</td>' for val in vals)+'</tr>'
    html+="""</tbody></table></div><p class="sub">ΔS 为航程误差（km），ΔV 为末速误差（m/s）。正号表示实际值大于目标。首次执行分歧以秒计，比较认证升力、构型编号和提交状态。中途结束案例显示停止时的记录。</p></section>
<p class="sub">设备为本机 6 进程。本次沿用 8 s 变构、0.1 s 独立审计与后置校正，真实 OCP 备用接管和 30 s 前视关闭。<br>
<a href="实验报告.md">完整报告</a>　<a href="dev_pairs.csv">开发集 CSV</a>　<a href="hold_pairs.csv">内部验证 CSV</a>　<a href="fit_pairs.csv">拟合集 CSV</a></p></main>
<script>
const el=id=>document.getElementById(id);
function render(){let n=0;const f=el('filter').value;for(const row of document.querySelectorAll('tr[data-kind]')){const x=row.dataset;const show=x.panel===el('panel').value&&(f==='all'||x.kind===f||(f==='change'&&['gain','lost'].includes(x.kind)));row.hidden=!show;if(show)n++}el('total').textContent=n+' 例';}
for(const e of document.querySelectorAll('select'))e.addEventListener('change',render);render()
</script></html>"""
    if dg.get('cloud'):
        html=html.replace('设备为本机 6 进程。','本机搜索，云端 96 核配对复飞。')
    return html

def build():
    q,rows,ok,dg=scope()
    destination=ROOT/'timing.json'
    t=read(destination) if destination.exists() else timeline()
    put('timing.json',json.dumps(t,ensure_ascii=False,indent=2)+'\n')
    put('实验报告.md',describe(q,rows,ok,dg,t))
    put('配对结果.html',view(q,rows,ok,dg))
    print('REPORT',ok['passes_screen'],t['wall_s'])

if __name__=='__main__':build()
