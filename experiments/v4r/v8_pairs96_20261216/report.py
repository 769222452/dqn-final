"""Build an offline view and an accessible text report from the checked results."""
from html import escape
from pathlib import Path
import csv
import json
import argparse
from collections import Counter

from experiments.v4r.teacher_pairs32_20261216.protocol import read,check

NAMES={"HH":"困难目标 × 原场景","CC":"对照目标 × 对照场景","HC":"困难目标 × 对照场景","CH":"对照目标 × 困难场景"}
PATTERNS={"scene_pattern":"结果随场景变化","target_pattern":"结果随目标变化",
          "both_crosses_hit":"交换后均命中","both_crosses_missed":"交换后均未命中","replay_drift":"重放有差异"}
REASON={"COMPLETED_HIT":"命中","COMPLETED_MISS":"飞完未中","CERTIFICATION_REJECTED":"认证拒绝",
        "PHYSICAL_CONSTRAINT_VIOLATION":"物理越限","EXECUTION_REJECTED":"执行拒绝",
        "AERODYNAMIC_MODEL_DOMAIN_EXIT":"模型域退出"}


def sheet(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(header,rows):
    line=lambda row:"| "+" | ".join(str(x) for x in row)+" |"
    return "\n".join([line(header),line(["---"]*len(header)),*[line(x) for x in rows]])


def display(root):
    s=read(root/"results/summary.json")
    h=read(root/"history/changes.json")["groups"]
    p=sheet(root/"results/contrasts24.csv")
    rows=sheet(root/"results/outcomes96.csv")
    check(len(p)==24 and len(rows)==96,"incomplete")
    g=s["groups"]
    a=g["all"]
    ct=a["patterns"]
    count=lambda k:ct.get(k,0)
    dominant=max(PATTERNS,key=count)
    first=next(r for r in p if r["pattern"]==dominant)
    result=lambda c:REASON[first[c+"_failure_category"]]
    txt=[]
    add=txt.append
    add("# 同一个目标换一个场景，结果会怎样")
    add("V4R 第八代冻结策略　·　种子 17　·　24 对训练案例　·　48 次重放与 48 次场景交换")
    add(f'在 {a["comparable"]} 对可比较案例中，{count("scene_pattern")} 对的命中结果随场景变化，'
        f'{count("target_pattern")} 对随目标变化。另有 {count("both_crosses_hit")} 对交换后均命中，'
        f'{count("both_crosses_missed")} 对交换后均未命中。')
    add(f'48 次原组合重放有 {s["matched"]} 次通过一致性核验。每对选取一个历史困难目标和同层的一个对照目标。'
        '困难目标原先未命中，对照目标原先命中。入选条件已用到这两项结局。不能把这 96 次的混合比例当作模型成功率。')
    add("## 1　看懂四种结果")
    add("交换的是完整场景，包含初态、气动偏差及沿途密度场。目标的航程与末速坐标、策略权重和成功条件均保持不变。")
    def flight_row(k):
        r=a[k]
        return [NAMES[k],r["hits"],r["counts"].get("COMPLETED_MISS",0),
                24-r["completed"],f'{r["mean_G"]:+.3f}']
    add(table(["组合，每行 24 例","命中","飞完未中","提前终止","平均回报"],
              [flight_row(k) for k in ("HH","HC","CH","CC")]))
    add(f'例如 {first["pair"]}，原困难案例 {first["case"]} 与原对照案例 {first["reference"]} 相互交换场景。'
        f'困难目标在原场景{result("HH")}，换到对照场景后{result("HC")}。'
        f'对照目标在原场景{result("CC")}，换到困难场景后{result("CH")}。')
    add(table(["配对类型","困难目标换场景","对照目标换场景","对数"],
              [[PATTERNS[k],u,v,count(k)] for k,u,v in [
                  ("scene_pattern","命中","未命中"),("target_pattern","未命中","命中"),
                  ("both_crosses_hit","命中","命中"),("both_crosses_missed","未命中","未命中"),
                  ("replay_drift","单列","单列")]]))
    add("结果随场景变化指两个目标都能在对照场景命中，都在困难场景未命中。结果随目标变化指困难目标在两个场景均未命中、对照目标均命中。两条交叉记录同成或同败，说明原来的目标与场景组合也需要单独研究。")
    add("## 2　按采样层与历史差距核对")
    def group(k,label):
        sub=g[k]
        return [label,sub["n"],sub["comparable"],*[sub["patterns"].get(t,0) for t in list(PATTERNS)[:4]]]
    add(table(["分组","总数","可比","随场景","随目标","交换均中","交换均未中"],
              [group(k,n) for k,n in [("all","全组"),("F","F 层"),("M","M 层"),
                                     ("near","近界"),("far","远界")]]))
    add("F 层指历史固定构型经验凸包内，M 层指历史变构经验凸包内且在固定经验凸包外。两层都用同一个允许变构的策略。"
        "历史最佳完整终点的航程、末速绝对误差分别除以 5 km、25 m/s，再取较大值。该值在 1 至 2 倍容差内的案例称近界，超过 2 倍称远界。分层只用于选样，每层每类各六对。")
    delta=a["difficult_delta"]
    if delta["mean"] is not None:
        add(f'可比的困难目标换场景后，回报上升 {delta["up"]} 例、持平 {delta["same"]} 例、下降 {delta["down"]} 例，均值变化 {delta["mean"]:+.3f}。改变场景并没有救回原任务。')
    opp=a["offset_pairs"]
    if opp:
        add(f'有 {opp} 对的两个场景初始速度偏差符号不同。在相同的 {opp*2} 个目标中，'
            f'初速偏低场景命中 {a["offset_counts"]["True"]} 次，初速不低场景命中 {a["offset_counts"]["False"]} 次。'
            "因其余环境因素一同交换，不能把差异归因于初速。")
    same=[x for x in p if x["reproduced"]=="True" and (float(x["HH_dv_offset"])<0)==(float(x["CC_dv_offset"])<0)]
    tight=[x for x in p if x["reproduced"]=="True" and float(x["distance_units"])<=1]
    add(f'事后复核发现，在初速偏差同号的 {len(same)} 对里，仍有 {sum(x["pattern"]=="scene_pattern" for x in same)} 对结果随场景改变。'
        f'只看两个目标间归一化欧氏距离不超过 1 的 {len(tight)} 对，其中 {sum(x["pattern"]=="scene_pattern" for x in tight)} 对结果随场景改变。'
        '这里用两项原容差归一化目标差。这些额外分组只描述已完成结果。')
    add("## 3　保留已取得的成绩")
    z=h["all"]
    def histrow(k,name):
        r=h[k]; v=r["counts"]; ci=r["interval"]
        return [name,r["n"],r["V8"]["outcomes"]["COMPLETED_HIT"],r["V9"]["outcomes"]["COMPLETED_HIT"],
                v.get("lost",0),v.get("recovered",0),f'{100*r["hit_delta_v8_minus_v9"]:+.2f}',
                f'[{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]']
    add(table(["训练面板","案例","V8 命中","V9 命中","丢失","恢复","V8 领先百分点","95% 区间"],
              [histrow(k,n) for k,n in [("all","全组"),("fit","拟合折"),("holdout","内部留出"),
                                      ("F","F 层"),("M","M 层")]]))
    add("同一场景的两个目标一起重采样 10,000 次，种子 703。第八代在历史全组领先，内部留出区间仍包含零。两代来自同一个训练种子，第八代又是事后观察的高点，不能据此宣称有稳定的泛化提升。")
    add(f'第九代失去 {z["lost"]["n"]} 例，恢复 {z["recovered"]["n"]} 例，其中 {z["recovered"]["prior_success"]} 例在第一至七代已成功过。'
        f'第八代平均回报 {z["V8"]["G"]:.3f}，第九代 {z["V9"]["G"]:.3f}。真实物理越限从 {z["V8"]["outcomes"]["PHYSICAL_CONSTRAINT_VIOLATION"]} 次变为 {z["V9"]["outcomes"]["PHYSICAL_CONSTRAINT_VIOLATION"]} 次。')
    def cause(key,title):
        v=z[key]
        return [title,*[v["misses"].get(k,0) for k in ("RANGE","SPEED","BOTH")],*v["error_bins"]]
    add(table(["按未命中的那一代统计","仅航程","仅末速","双超","至多 1.25 倍","1.25 至 2 倍","超过 2 倍"],
              [cause("lost","第九代丢失"),cause("recovered","第九代恢复")]))
    add("上表左侧按超差项目分组，右侧按较大归一化误差分组，不能横向相加。43 个发生命中变化的案例两代都飞完了 1200 秒。提前终止另列在完整历史表中。")
    add("## 4　决策与证据边界")
    add("保留第八代和第九代。此次交叉没有改变原任务下的可行性证据。原来没有成功参照的 120 例中仍有 120 例未获同条件成功证据。某个目标在另一环境命中，只能说明它在该环境有成功记录。未命中同样不能证明任务物理不可达。")
    add("下一轮先在同一目标、同一扰动下寻找独立的成功参照，再决定是否进行新的学习实验。按完整场景隔离拟合和验证，单列救回案例、原成功丢失、平均回报、物理越限与认证拒绝。未进行同条件对照的建议继续标为未评价。")
    add("本轮只跑了冻结策略。未训练、更新、部署或推送模型，未读取最终测试集。样本来自拟合折且按历史结局筛选，比例不外推到剩余 120 例或总体任务。")
    add("这批结果最值得检验的假设是，同一目标在不同环境下能否保持表现。建议下一步采用事先选定、覆盖不同难度的任务与全新独立扰动交叉，避免继续按成败配对选样。需要分辨初速影响时，应在同一任务和其余环境因素不变的条件下另做单因素对照。")
    add("## 5　逐对明细")
    add(table(["配对","层","原困难案例","原对照案例","困难换场景","对照换场景","观察"],
        [[x["pair"],x["stratum"],x["case"],x["reference"],REASON[x["HC_failure_category"]],
          REASON[x["CH_failure_category"]],PATTERNS[x["pattern"]]] for x in p]))
    add("作业 39585598 使用 48 核、44 个工作进程。2026 年 12 月 16 日 18:17:32 至 18:22:03 运行，墙钟时间 4 分 31 秒，退出码 0。原模型、全库 2091 个构型、8 秒过渡、原有真实 OCP 备用和前视关闭配置均保持不变。每次重放核对计划、请求、执行、3 秒状态、终点和回报。时间开销单独记录。重放漂移的组合保留在原分母中，单列并排除于模式解释。")
    add(table(["核验项","SHA 或标识"],[["采集代码",s["source"]],["策略",s["policy"]],
        ["实验",s["id"]],["原始索引",s["index"]],["配置",s["config"]],["物理依赖",s["physical"]]]))
    return txt,rows,p


def viewer(sections,rows,pairs):
    css="""*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#243e51;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1110px;background:white;margin:auto;padding:40px clamp(16px,5vw,65px)}
small{color:#446478}h1,h2{color:#15354f;line-height:1.32}h1{font-size:clamp(25px,3.2vw,39px);margin:15px 0}
h2{font-size:23px;border-top:1px solid #b7cbd6;margin:36px 0 12px;padding-top:23px}
p{margin:12px 0}.focus{background:#eff7f7;border-left:4px solid #127974;color:#154c57;padding:15px 18px;font-weight:600}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #d8e3ea}td:first-child,th:first-child{text-align:left}
th{background:#e5eff5;color:#143a54}tr:nth-child(even){background:#f5f8fa}.scroll{overflow:auto;margin:14px 0}
select{font:inherit;color:#194459;max-width:100%;padding:6px;border:1px solid #bad0dc;background:white;border-radius:4px;margin:2px 10px 2px 0}
#view{background:#f5f8fa;padding:16px;margin-top:22px;border-top:3px solid #245e87}
#caseTitle{color:#183f5b;font-weight:bold}#view td{background:white}
.pairbox{display:grid;gap:4px;grid-template-columns:repeat(12,1fr);min-width:510px;margin:10px 0 15px}
button{cursor:pointer;font:inherit;padding:7px 0;color:white;border:none;font-size:14px;font-weight:600}
button[aria-pressed=true]{outline:3px solid #102f44;outline-offset:1px}
.chips{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;margin-top:12px}
.chips i{display:inline-block;width:10px;height:10px;margin-right:6px}
@media print{body{background:white;font-size:11pt}main{padding:0}h2{break-after:avoid}
.scroll{break-inside:avoid}table{font-size:8pt;white-space:normal;overflow-wrap:anywhere}td,th{padding:4px}#view{display:none}}"""
    colors={"scene_pattern":"#186383","target_pattern":"#18796f","both_crosses_hit":"#74659b",
            "both_crosses_missed":"#ad6033","replay_drift":"#9c464d"}
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
           '<title>V4R · 24 对交叉验证</title><style>'+css+'</style><main><small>V4R　 /　 2026 年 12 月 16 日　 /　 冻结策略评价</small>']
    for i,para in enumerate(sections):
        if para.startswith('#'):
            level=para.count('#')
            parts.append(f'<h{level}>'+escape(para[level:].strip())+f'</h{level}>')
        elif para.startswith('|'):
            parts.append('<div class="scroll"><table>')
            for j,line in enumerate(para.splitlines()):
                if j==1:continue
                tag="td" if j else "th"
                parts.append('<tr>'+''.join(f'<{tag}>{escape(val.strip())}</{tag}>' for val in line.strip('|').split('|'))+'</tr>')
            parts.append('</table></div>')
        else:
            parts.append(('<p class="focus">' if i==2 else '<p>')+escape(para)+'</p>')
        if i==3:
            parts.append('<section id="view"><b>选择一对案例，查看四次完整评价</b><div class="chips">')
            counts=Counter(x["pattern"] for x in pairs)
            for k,col in colors.items():
                if counts[k]:
                    parts.append(f'<span><i style="background:{col}"></i>{PATTERNS[k]} · {counts[k]} 对</span>')
            parts.append('</div><div class="scroll"><div class="pairbox">')
            for x in pairs:
                parts.append(f'<button aria-pressed="false" style="background:{colors[x["pattern"]]}" title="{PATTERNS[x["pattern"]]}" id="{x["pair"]}">{x["pair"]}</button>')
            parts.append("""</div></div><div id="caseTitle"></div>
<div class="scroll"><table><thead><tr><th>组合</th><th>扰动场景</th><th>结局</th><th>航程差 / km</th><th>末速差 / (m/s)</th><th>回报</th></tr></thead>
<tbody id="cells"></tbody></table></div><small>偏差取实际值减目标值。颜色表示该对案例的观察结果。点击编号可切换。</small></section>""")
    payload=json.dumps([pairs,rows,NAMES,PATTERNS,REASON],ensure_ascii=False).replace("<","\\u003c")
    parts.append("""</main><script>
const [groups,rows,names,patterns,reasons]=REPLACE;
const $=k=>document.getElementById(k);
function choose(pair){
  for(const k of groups) $(k.pair).setAttribute('aria-pressed',String(k.pair===pair));
  const r=groups.find(x=>x.pair===pair);
  $('caseTitle').textContent=[pair,r.case,r.reference,patterns[r.pattern]].join('　·　');
  const node=$('cells');node.replaceChildren();
  for (const slot of ['HH','HC','CH','CC']){
    const v=rows.find(q=>q.pair===pair&&q.slot===slot);
    const tr=document.createElement('tr');
    for(const f of [names[slot],v.scenario_id,reasons[v.failure_category],
                     (+v.dD_km).toFixed(3),(+v.dV_mps).toFixed(3),(+v.G).toFixed(3)]){
       const td=document.createElement('td');td.textContent=f;tr.append(td);
    }
    node.append(tr);
  }
}
for(const q of groups)$(q.pair).onclick=()=>choose(q.pair);
choose(groups[0].pair);
</script></html>""".replace('REPLACE',payload))
    return ''.join(parts)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    txt,rows,p=display(root)
    for filename,body in (("report_ZH.md","\n\n".join(txt)+"\n"),("report_ZH.html",viewer(txt,rows,p))):
        (root/filename).write_text(body,encoding="utf8")
