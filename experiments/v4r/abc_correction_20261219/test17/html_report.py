"""Render only the limited Markdown used in the experiment report, offline and self contained."""
import re,html,base64
from .audit import R,c
def put(p,s):c.atom(p,s.encode("utf8"))
def inline(s):
    return re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',html.escape(s))
def main():
    lines=(R/'实验总结.md').read_text(encoding='utf8').splitlines()
    out=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三例航程不足与末速偏高的复核及课程学习准备 · 种子 17</title>
<style>
body{background:#f1f5f8;margin:0;color:#1b354b;font:16px/1.85 "Microsoft YaHei",sans-serif}
main{max-width:1060px;margin:24px auto;background:#fff;padding:4vw}
header{font-size:14px;color:#00766f;font-weight:bold;letter-spacing:.1em}
h1{font-size:clamp(22px,3.8vw,34px);line-height:1.4;margin:12px 0 25px}
h2{font-size:22px;margin-top:36px;border-top:1px solid #acc6cc;padding-top:24px}
strong{color:#00766f}p{overflow-wrap:anywhere;margin:12px 0}figure{margin:1.4em auto;text-align:center}
img{width:100%;display:block}section{overflow-x:auto}table{font-size:14px;min-width:100%;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:8px 9px;border-bottom:1px solid #dbe4ea}th{color:white;background:#244766}td{white-space:nowrap}tr:nth-child(even){background:#f1f6f9}
th:first-child,td:first-child{text-align:left}tr:hover td{background:#e2f2ef}
@media print{body{background:white}main{padding:0;margin:0}table{font-size:11px}td,th{padding:5px}figure,tr{break-inside:avoid}h2{break-after:avoid}img{max-height:82vh;object-fit:contain}}
</style><main><header>Center17　 /　 变构飞行仿真　 /　 训练种子 17</header>''']
    tab=False
    for s in lines+['']:
        if not s.startswith('|')and tab:
            out.append('</table></section>');tab=False
        if not s:continue
        if s.startswith('|'):
            if s.startswith('|---'):continue
            elem='td'if tab else'th'
            if not tab:out.append('<section><table>');tab=True
            out.append('<tr>'+''.join(f'<{elem}>'+inline(v)+f'</{elem}>'for v in s[1:-1].split('|'))+'</tr>')
        elif s.startswith('!['):
            alt,name=s[2:-1].split('](')
            fp=R/name
            if fp.parent!=R or fp.suffix!='.png':raise ValueError(name)
            out.append('<figure><img alt="'+html.escape(alt)+'" src="data:image/png;base64,'+base64.b64encode(fp.read_bytes()).decode()+'"></figure>')
        else:
            h='h1'if s.startswith('# ')else'h2'if s.startswith('## ')else'p'
            out.append('<'+h+'>'+inline(s.lstrip('# '))+'</'+h+'>')
    put(R/'实验总结.html','\n'.join(out)+'</main></html>')
if __name__=='__main__':main()