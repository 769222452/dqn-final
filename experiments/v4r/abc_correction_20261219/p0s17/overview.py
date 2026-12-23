"""A self-contained, local Chinese review page with linked evidence tables."""
import base64,html,re
from .analysis import *
def render(blob):
    tag=False;buf=[]
    for s in blob.splitlines()+['']:
        line=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',html.escape(s))
        if tag and not line.startswith('|'):
            buf.append('</table></div>');tag=False
        if not line:continue
        if line.startswith('|'):
            if line.startswith('|---'):continue
            el='td' if tag else 'th'
            if not tag:buf.append('<div><table>')
            buf.append('<tr>'+''.join('<'+el+'>'+v.strip()+'</'+el+'>' for v in line.strip('|').split('|'))+'</tr>')
            tag=True
        elif line.startswith('#'):
            n=len(line)-len(line.lstrip('#'))
            buf.append(f'<h{n}>'+line[n:].strip()+f'</h{n}>')
        else:buf.append('<p>'+line+'</p>')
    return '\n'.join(buf)
def overview():
    directory=ROOT/'review'
    q=load(directory/'统计.json')
    fig=lambda name:'<figure><img width="100%" alt="'+name+'" src="data:image/png;base64,'+base64.b64encode((directory/(name+'.png')).read_bytes()).decode('ascii')+'"></figure>'
    s=q['panels']['dev'];p=s['pairs']['final-base'];v=s['methods']['final']
    h=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Center17 联合策略验证</title>
    <style>body{margin:0;color:#18344d;background:#edf3f8;font:16px/1.8 "Microsoft YaHei",sans-serif}
    main{max-width:1060px;margin:auto;background:white;padding:3vw}h1,h2,h3{line-height:1.45;break-after:avoid}h1{color:#184e78}
    h2{border-bottom:1px solid #cbdae6;margin-top:1.6em;padding-bottom:.2em}strong{color:#076b65}
    table{font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap}th,td{text-align:right;padding:.45em .6em;border-bottom:1px solid #cfdde7}
    th{color:white;background:#1c5178}th:first-child,td:first-child{text-align:left}tr:nth-child(odd){background:#f1f6fa}div{overflow:auto}
    figure{max-width:960px;margin:1.5em auto;break-inside:avoid}header{color:#50748e;letter-spacing:.06em;font-weight:bold}
    @media print{body{font-size:10pt}main{padding:0}td,th{font-size:7pt;padding:2px}img{max-width:85%}}</style>
    <main><header>Center17　/　种子 17　/　BSCC-T6　/　作业 39772766</header>''']
    h.append('<h1>开局与后续修正的联合训练</h1>')
    h.append(f"<p>冻结策略在原开发集命中 <strong>{v['hit']}/120（{v['hit']/1.2:.2f}%）</strong>，较同期基线救回 {p['gained']} 例，损失 {p['lost']} 例。原 9 例大幅短缺任务中命中 {len(q['old9_hits'])} 例。旧开发集有历史使用记录，本轮未使用正式测试集。</p>")
    h.append(fig('联合训练与消融'))
    h.append('<p>四种方法在完全相同的 40 个内部验证和 120 个开发任务上复飞。虚线为 90%，开发集至少需要命中 109 例才能超过该线。</p>')
    train=(directory/'训练与验收.md').read_text(encoding='utf-8')
    h.append(render(train).replace('<h2>开发集中各分组',fig('训练集逐轮变化')+'<h2>开发集中各分组'))
    h.append(render((directory/'配对复核.md').read_text(encoding='utf-8')))
    h.append('</main></html>')
    c.atom(directory/'结果总览.html','\n'.join(h).encode('utf-8'))
if __name__=='__main__':overview()
