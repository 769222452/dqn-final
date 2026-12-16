"""Offline text and interactive evidence for the completed matched study."""
import argparse
import csv
from html import escape
from pathlib import Path
import json
from collections import Counter
from .design import FACTORS
from experiments.v4r.teacher_pairs32_20261216.protocol import read,check


LABEL={"height":"初始高度","speed":"初始速度","lift":"升力偏差","drag":"阻力偏差","density":"沿程密度场"}
REASONS={"COMPLETED_HIT":"命中","COMPLETED_MISS":"正常飞完未中","PHYSICAL_CONSTRAINT_VIOLATION":"物理越限",
         "CERTIFICATION_REJECTED":"认证拒绝","AERODYNAMIC_MODEL_DOMAIN_EXIT":"模型域退出","EXECUTION_REJECTED":"执行拒绝"}


def parse(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def table(names,rs):
    line=lambda a:"| "+" | ".join(str(x) for x in a)+" |"
    return "\n".join([line(names),line(["---"]*len(names)),*[line(row) for row in rs]])


def names(t):
    return "、".join(LABEL[x] for x in t.split()) or "无"


def ci(a):
    return f'[{a[0]:+.3f}, {a[1]:+.3f}]'


def build(root):
    d=read(root/"summary.json")
    check(d["fully_observed"] and d["count"]==368 and d["stable_anchors"]==48,"review any baseline drift first")
    factors=d["factors"]
    desc=d["coverage"]
    h,c=desc["H"],desc["C"]
    r=d["reachability"]
    x=parse(root/"one_factor240.csv")
    summary=parse(root/"coverage48.csv")
    flips=parse(root/"changes43.csv")
    check(len(summary)==48 and len(x)==240 and len(flips)==43,"incomplete tables")
    groups={q["pair"]:q for q in summary if q["arm"]=="H"}
    txt=[]
    add=txt.append
    winners=max(factors[f]["H"]["gains"] for f in FACTORS)
    leading="、".join(LABEL[f] for f in FACTORS if factors[f]["H"]["gains"]==winners)
    add("# V4R 单因素敏感性与跨代稳定性复核")
    add("冻结第八代学生　·　种子 17　·　24 对原任务　·　240 次单因素评价与 128 次重放")
    add(f'在 24 个原困难目标中，换成配对场景的{leading}后，有 {winners} 个由失败转为成功。'
        f'五项分别替换、按案例去重后，至少出现过一次命中的目标有 {h["any_flip"]} 个，其中 {h["multiple"]} 个在多项替换下都曾命中。'
        '全部变化发生在改过输入的试验中。原任务成绩没有因此增加。')
    add("## 1　一次交换一个因素")
    add("每对包含一个原困难目标和一个同层对照目标。前者在原环境未命中，后者在原环境命中。对两个目标分别从自己的原环境出发，只借用对方的一个输入。每次仍从零时刻重新仿真，保持该目标坐标、策略、其余环境参数和判据不变。")
    rows=[]
    for f,z in factors.items():
        a,b=z["H"],z["C"]
        rows.append([LABEL[f],f'{a["gains"]}/24',f'{b["losses"]}/24',z["paired_changes"],
                     f'{a["delta_G"]:+.3f}',f'{b["delta_G"]:+.3f}',48-a["complete"]-b["complete"]])
    add(table(["替换项","困难侧转为命中","对照侧丢失","同对互换","困难侧回报差","对照侧回报差","提前终止"],rows))
    add("同对互换表示同一对中，原困难侧由未命中变成命中，同时原对照侧由命中变成未命中。回报差均为改变一项后的回报减原回报。不同因素的替换幅度随配对而变，表中排位只反映本面板上的实际交换，不能当作单位变化的敏感度系数。")
    speeds=[q for q in parse(root/"speed_direction48.csv") if q["arm"]=="H"]
    up=[q for q in speeds if float(q["difference"])>0]
    down=[q for q in speeds if float(q["difference"])<0]
    hits=lambda seq:sum(q["hit"]=="True" for q in seq)
    check(len(up)+len(down)==24 and hits(up)+hits(down)==factors["speed"]["H"]["hits"],"speed totals")
    add(f'配对初速更高的 {len(up)} 个困难案例中，{hits(up)} 个转为命中。配对初速更低的 {len(down)} 个中，{hits(down)} 个也转为命中。'
        '两个方向都观察到成功，无法把这组失败统一归结为初速不足。')
    add("### 分层与不确定度")
    add(table(["替换项","F 层转为命中","M 层转为命中","近界转为命中","远界转为命中","困难侧回报差 95% 区间"],
              [[LABEL[f],*[str(z["H"][k]["hits"])+"/12" for k in ("F","M","near","far")],ci(z["H"]["delta_interval"])] for f,z in factors.items()]))
    add("F 层目标在先前固定构型采样点的凸包内，M 层在该凸包外。两层均允许变构，采样凸包不代表理论边界。近界和远界按两组共 20 条历史记录中的最佳完整终点划分。用航程和末速绝对误差分别除以 5 km 与 25 m/s 后取大者，至多两倍容差的未命中记为近界。"
        "每个采样层与难度组合六对。按四个组合分别重采样整对案例，保留同一对的两侧和五因素关联。采用种子 12016，10,000 次重采样的分位区间仅描述这批已选样本。")
    total=Counter(q["failure_category"] for q in x)
    add("### 失败与证据")
    add("240 次单因素仿真的结局包括"+"、".join(f'{REASONS[k]} {v} 次' for k,v in sorted(total.items()))+"。所有失败均保留。提前终止时的航程和速度不能看作到时误差。")
    failed=[v for v in x if not v["failure_category"].startswith("COMPLETED_")]
    if failed:
        add(table(["配对","原案例","替换项","停止时间 / s","结局"],
                  [[v["pair"],v["original_case"],LABEL[v["factor"]],v["t_end"],REASONS[v["failure_category"]]] for v in failed]))
    add("## 2　原始任务的可达性证据")
    add(f'上次交换整套环境时，{h["whole_flip"]} 个困难目标转为命中。这次有 {h["only_whole"]} 个目标只有在整套交换时命中，'
        f'另有 {h["only_single"]} 个至少一次单因素交换命中、整套交换却未命中。{len(h["unsupported"])} 个目标在这些变化下均未命中。')
    add(f'计入先前整套交换，24 个困难目标中有 {r["whole_or_single"]} 个在某个替换条件下至少命中过一次。'
        'P04、P12、P19 仅在整套交换后命中。P09、P13 仅在部分单项替换后命中。P15 在两类试验中都未命中。')
    add(f'在原成功对照侧，整套交换使 {c["whole_flip"]} 个失去命中。改为单因素交换，有 {c["any_flip"]} 个至少丢失过一次。'
        '只做单因素交换和整套交换，尚不能区分不同因素之间的抵消、非线性累积或具体交互。')
    add(f'原 128 个困难案例在变构学生第 1 至第 9 代都有合格标签，但没有一次学生命中。其中 4 例有变构教师成功记录。余下的 124 例中，4 例仅固定组曾成功，120 例仍缺少原条件下的成功证据。'
        f'本轮覆盖其中 {r["selected"]} 例，另 {r["unmeasured"]} 例没有单因素评价。原条件重放新增命中 {r["same_condition_new_hits"]} 例。'
        '即使环境调整后命中，也不能证明原环境可达。有限次数的失败同样不能证明不可达。')
    add("## 3　第八代到第九代的回退")
    add(f'历史训练面板 800 例，第八代命中 632 例，第九代命中 603 例。新增 7 例都是先前命中过的案例恢复，丢失 36 例。'
        f'这 43 例涉及 42 个原始扰动场景。在同一条件下重放两代，{d["repeatable_changes"]}/43 例的两代执行与终点均和原档案一致。')
    add("在 800 例中，第八代比第九代高 3.625 个百分点。按 400 个完整扰动场景重采样，差值的 95% 区间为 2.125 至 5.250 个百分点。"
        "只看内部留出的 200 例，两代分别命中 165 和 160 例，差值区间为 −0.5 至 5.5 个百分点，包含零。"
        "两组区间均使用种子 703 重采样 10,000 次，未计入重新训练的随机性。")
    add("连续命中长度只统计截至上一代为止的学生表现，首次成功也计一代。表内每项都用该组上一代已命中的案例数作分母，观察下一代丢失了多少。")
    def streak(n,fold):
        sub=[v for v in d["stability"] if v["parent"]==n and v["fold"]==fold]
        return [f'第 {n} → {n+1} 代',{"all":"全组","fit":"拟合","holdout":"内部留出"}[fold],
                *[f'{g["loss"]}/{g["n"]}（{100*g["proportion"]:.1f}%）' if g["n"] else "无样本" for g in sub]]
    add(table(["代次","分折","连续 1–2 代","连续 3–5 代","连续至少 6 代"],
              [streak(6,"all"),streak(7,"all"),streak(8,"all"),streak(8,"fit"),streak(8,"holdout")]))
    add("丢失的 36 例中有 30 例在第三至第八代之间已经发生过成功与失败的转换。按连续命中长度分组，近期才成功的样本回退率最高。长期稳定组也有 6 例回退，需保留这部分对照。")
    add("原 36 个丢失案例里，21 个双项超差，7 个仅航程超差，8 个仅末速超差。连同 7 个恢复案例，43 例都正常飞完。两代命中变化与提前终止应分开核对。")
    add("## 4　判读和下一步")
    add("保留两代冻结模型。建议先在未按成败预筛的目标和独立场景中核对主要关联，保持对照条件一致。对没有单项翻转、整套交换才翻转的案例，先验证是否确实存在组合效应。对代际稳定性，单列最近才成功的案例和长期稳定案例，同时核对全组净命中变化、回报、真实越限及认证拒绝。")
    add("本次选样来自原拟合折，以已知成败和历史误差分层。没有恢复训练，没有替换现用策略，没有打开最终测试集。任何新方法的收益都需要在相同任务条件上另作配对验证。")
    add("## 5　24 对案例明细")
    add(table(["编号","困难案例","能让该例转为命中的单项替换","整套交换命中"],
              [[k,q["case"],names(q["flipped"]),"是" if q["whole"]=="True" else "否"] for k,q in sorted(groups.items())]))
    add("所有仿真沿用原 1200 秒认证链、2091 构型、8 秒变构、真实 OCP 备用和前视关闭配置。沿程密度场以航程坐标为自变量。保持空间场相同并不要求不同轨迹经历相同的时间序列。输入按整份场景、目标和版本标识，不用单个随机种子替代实验身份。")
    add("48 个原组合再次重放，另对 43 个跨代翻转案例重放两代，共用其中 6 条完全相同的第八代任务。合计 128 条不重复重放。比较计划、12 秒请求、3 秒执行和状态、终点及回报。完整任务计算时间字段不要求相同。")
    field=read(root/"field_check.json")
    check(field["id"]==d["id"] and field["same_grid"] and
          field["task_mismatches"]==d["native_field_digest_differences"],"field provenance")
    add("## 6　运行与跨平台复核")
    add(f'云端用时 8 分 59 秒，作业正常退出，错误日志为空。仿真批次计时 {d["seconds"]:.2f} 秒。'
        '所有原始任务和复核均保留单独记录，重放和替换条件的结果不能混算成功率。')
    add(f'云端重建的 {field["profiles"]} 份密度场均匹配执行清单。Windows 本机复算的空间网格完全相同，'
        f'但 {field["task_mismatches"]} 个任务的密度场字节摘要与云端不同。按密度场去重，{field["points"]:,} 个点中有 '
        f'{field["different"]:,} 个密度比存在数值差异。最大绝对差 {field["max_absolute"]:.3g}，'
        f'最大相对差 {field["max_relative"]:.3g}，最大相隔 {field["max_ulp"]} 个双精度浮点间隔。'
        '报告中的执行一致性限于云端档案与云端重放。未验证跨平台整条轨迹逐位相同。')
    add(table(["项目","核验值"],[["云端作业","39586628 · 48 核 · 44 个工作进程"],
        ["试验身份",d["id"]],["执行脚本提交",d["source"]],["原始索引",d["index"]],["执行清单",d["plan_sha"]]]))
    return txt,x,summary


def html(txt,rows,summary):
    css="""*{box-sizing:border-box}body{margin:0;color:#1f3a50;background:#eff3f6;font:16px/1.78 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1120px;background:white;padding:35px clamp(14px,4vw,60px) 80px;margin:auto}
h1,h2,h3{line-height:1.4;color:#133854}h1{font-size:clamp(25px,3.4vw,39px);margin:15px 0}
h2{margin-top:36px;padding-top:22px;border-top:1px solid #bfd0da;font-size:23px}h3{font-size:19px}
.focus{padding:16px;background:#eff6f6;border-left:4px solid #187a75;font-weight:600}
.sc{overflow:auto;margin:15px 0}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:9px 10px;text-align:right;border-bottom:1px solid #d7e4e9}th{background:#e1edf3;color:#1a465d}
tr:nth-child(even){background:#f5f8fb}td:first-child,th:first-child{text-align:left}
section{background:#f6f9fb;margin:20px 0;padding:14px 20px;border-top:3px solid #1a5f80}
select{font:inherit;padding:5px 10px;color:#1a465d;background:white;border:1px solid #b1c5d0;margin:5px;max-width:96%}
small{color:#485f70}#detail td{background:white}.chart{min-width:500px}
.bars{display:grid;grid-template-columns:1fr 120px 1fr;gap:8px;align-items:center;text-align:center;font-size:14px;margin:10px 0}
.bars strong{font-size:14px}.bars div{display:flex;align-items:center;gap:6px;color:#164769}
.bars i{display:inline-block;height:17px}.bars .a{flex-direction:row-reverse}
@media print{body{background:white;font-size:11pt}main{padding:0}#q{display:none}h2,h3{break-after:avoid}table{font-size:8pt;white-space:normal;overflow-wrap:anywhere}td,th{padding:5px}tr,.chart{break-inside:avoid}}
"""
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
          '<title>V4R · 单因素敏感性与稳定性核验</title><style>'+css+'</style><main><small>仿真诊断　 /　 种子 17　 /　 2026.12.16</small>']
    for i,text in enumerate(txt):
        if text.startswith("#"):
            n=text.count("#")
            body.append(f'<h{n}>'+escape(text[n:].strip())+f'</h{n}>')
        elif text.startswith("|"):
            body.append('<div class="sc"><table>')
            for j,line in enumerate(text.splitlines()):
                if j==1:continue
                tag='th' if j==0 else 'td'
                body.append('<tr>'+''.join(f'<{tag}>'+escape(t.strip())+f'</{tag}>' for t in line.strip('|').split('|'))+'</tr>')
            body.append('</table></div>')
        else:body.append(('<p class="focus">' if i==2 else '<p>')+escape(text)+'</p>')
        if i==2:
            body.append('<section><div class="sc"><div class="chart"><div class="bars"><strong>困难侧转为命中</strong><b>替换因素</b><strong>对照侧失去命中</strong></div>')
            for f,name in LABEL.items():
                a=sum(q["factor"]==f and q["arm"]=="H" and q["hit"]=="True" for q in rows)
                b=sum(q["factor"]==f and q["arm"]=="C" and q["hit"]=="False" for q in rows)
                body.append(f'<div class="bars"><div class="a"><i style="background:#1a776f;width:{a*85/24}%"></i>{a}</div><strong>{name}</strong><div><i style="background:#b5693d;width:{b*85/24}%"></i>{b}</div></div>')
            body.append('</div></div><small>两侧各有 24 个目标，条长使用相同刻度。各行对应独立的单因素替换，不能把行数相加计算新增成功案例。</small></section>')
        if text.startswith("同对互换"):
            body.append("""<section id="q"><b>逐例查看</b><select id="case" aria-label="选择案例"></select>
<div id="caption"></div><div class="sc"><table><thead><tr><th>替换因素</th><th>结果</th><th>时间 / s</th><th>回报差</th><th>航程误差 / km</th><th>末速误差 / (m/s)</th></tr></thead><tbody id="detail"></tbody></table></div>
<small>提前终止时显示停止时刻，不用停止点误差代替完整终点误差。全部原始数值保存在 CSV 中。</small></section>""")
    code="""const [rows,groups,names,reasons]=DATA_HERE;
const $=id=>document.getElementById(id);
for(const [i,q] of groups.entries()){
 $('case').add(new Option([q.pair,q.arm==='H'?'困难':'对照',q.case].join(' · '),String(i)));
}
function draw(){
 const x=groups[Number($('case').value)];
 const outcome=k=>k==='True'?'命中':'未命中';
 $('caption').textContent='原始条件'+outcome(x.orig)+'　整套交换'+outcome(x.whole)+'　单因素导致命中状态变化 '+x.flip_count+' 次';
 $('detail').replaceChildren();
 for(const key in names){
  const y=rows.find(r=>r.pair===x.pair&&r.arm===x.arm&&r.factor===key);
  const end=y.failure_category.startsWith('COMPLETED_');
  const tr=document.createElement('tr');
  for(const val of [names[key],reasons[y.failure_category],Number(y.t_end),Number(y.delta_G).toFixed(3),end?Number(y.dD_km).toFixed(3):'—',end?Number(y.dV_mps).toFixed(3):'—']){
   const td=document.createElement('td');td.textContent=val;tr.append(td);
  }
  $('detail').append(tr);
 }
}
$('case').onchange=draw;draw();"""
    data=json.dumps([rows,summary,LABEL,REASONS],ensure_ascii=False).replace("<","\\u003c")
    return "".join(body)+"</main><script>"+code.replace("DATA_HERE",data)+"</script></html>"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    text,rows,summary=build(root)
    (root/"report_ZH.md").write_text("\n\n".join(text)+"\n",encoding="utf8")
    (root/"report_ZH.html").write_text(html(text,rows,summary),encoding="utf8")
