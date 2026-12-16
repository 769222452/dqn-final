"""Offline report with a keyboard-accessible case explorer."""
import json

def page(body,d,cross,panel):
    data=json.dumps(dict(cross=cross,panel=panel),ensure_ascii=False,allow_nan=False)
    data=data.replace("<","\\u003c")
    front="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4R · 任务、扰动与教师建议的配对诊断</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#253f54;background:#f1f5f8;font:16px/1.8 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1110px;background:white;margin:auto;padding:40px clamp(18px,4vw,65px) 80px}
h1,h2,h3{color:#15334d;line-height:1.42}h1{font-size:clamp(26px,3.4vw,40px);margin:12px 0}
h2{font-size:24px;border-top:1px solid #cbdbe4;padding-top:28px;margin-top:42px}
h3{font-size:19px;margin:26px 0 6px}p{margin:12px 0} .note{font-weight:600;color:#10486a;background:#eef6fa;
border-left:4px solid #277493;padding:16px 22px}img{width:100%;display:block;margin:14px auto}
table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px 10px;text-align:right;border-bottom:1px solid #d7e4eb}tr:nth-child(even){background:#f5f8fa}
th{font-weight:600;background:#e5eff5;color:#164b67}td:first-child,th:first-child{text-align:left}
.scroll{overflow-x:auto;margin:16px 0} .top{color:#356b83;letter-spacing:.05em;font-weight:600;font-size:14px}
section{border:1px solid #cadce6;border-top:3px solid #206180;padding:12px 20px;margin:24px 0}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
select{font:inherit;border:1px solid #adbfcb;color:#183c56;background:white;padding:4px 10px;max-width:100%;border-radius:5px}
#detail {font-size:15px;color:#42657a} small{font-size:14px;color:#476277}
@media print{main{max-width:100%;padding:0}body{background:white;font-size:11pt} section,.top{display:none}
img,.scroll{break-inside:avoid;overflow:visible}table{font-size:8pt;white-space:normal;overflow-wrap:anywhere}td,th{padding:5px}
h2,h3{break-after:avoid}img{max-height:68vh;object-fit:contain}}
</style>
<main><div class="top">V4R　 /　 冻结策略诊断　 /　 种子 17</div>"""
    viewer="""<section aria-label="逐例查看">
<div class="controls"><b>逐例查看</b>
<select aria-label="选择面板" id="which"><option value="cross">64 个交叉组合</option><option value="panel">32 个历史案例</option></select>
<select aria-label="选择案例" id="case"></select></div>
<div id="detail"></div><div class="scroll"><table><thead><tr><th>开局 → 续接</th><th>结局</th><th>回报</th>
<th>时间 / s</th><th>航程偏差 / km</th><th>速度偏差 / (m/s)</th><th>切换次数</th></tr></thead>
<tbody id="current"></tbody></table></div>
<small>偏差以实际值减目标值计算。提前终止时显示停止点偏差，不能与完整到时偏差混作末端误差。</small></section>"""
    suffix="""</main><script>
const db=DATA_HERE;
const $=id=>document.getElementById(id);
const names={SS:'学生 → 学生',TS:'教师 → 学生',ST:'学生 → 教师',TT:'教师 → 教师',historical_TT:'历史教师全程'};
const outcomes={COMPLETED_HIT:'命中',COMPLETED_MISS:'飞完未命中',CERTIFICATION_REJECTED:'认证拒绝',
PHYSICAL_CONSTRAINT_VIOLATION:'物理越限',AERODYNAMIC_MODEL_DOMAIN_EXIT:'模型域退出',EXECUTION_REJECTED:'执行拒绝'};
function renderTable(){
 const row=db[$('which').value][Number($('case').value)];
 $('detail').textContent='目标航程 '+row.range_target+' km　目标末速 '+row.speed_target+' m/s　场景 '+row.scenario
   +(row.hard==='True'?'　历史困难组':'');
 $('current').replaceChildren();
 for (const a of Object.keys(names)){
  function value(k){return row[a+'_'+k]}
  if(!value('failure_category'))continue;
  const tr=document.createElement('tr');
  const cells=[names[a],outcomes[value('failure_category')]||value('failure_category'),Number(value('G')).toFixed(3),
   Number(value('t_end')).toFixed(0),Number(value('dD_km')).toFixed(3),Number(value('dV_mps')).toFixed(3),value('n_switches')];
  cells.forEach(v=>{let td=document.createElement('td');td.textContent=v;tr.append(td)});
  $('current').append(tr)
 }
}
function fill(){
 const choice=$('which').value;
 $('case').replaceChildren();
 db[choice].forEach((r,i)=>{
  let label=choice==='cross'?r.target.slice(-2)+' × E'+(Number(r.environment)-16121639):r.case;
  $('case').add(new Option(label,i))
 });
 renderTable()
}
$('which').onchange=fill;$('case').onchange=renderTable;fill();
</script></html>"""
    return front+body.replace("<h2>",viewer+"<h2>",1)+suffix.replace("DATA_HERE",data)
