"""Build a local, self-contained interactive comparison of the actual terminal errors."""
from pathlib import Path
import json
import sys
from .report import load, check


def document(d):
    primary, shadow, extra=[load(d/n) for n in ('results.json','shadow_results.json','failure_results.json')]
    items=[]
    def add(task,plots):
        case=task["case"]
        curves=[]
        for x in plots:
            q=x['row']
            curves.append([q['dD_km'],q['dV_mps'],q['hit'],q['G'],q['failure_category'],
                           x['intervention']['index']*48 if x['intervention'] else None])
        items.append(dict(role=task['role'],seed=case['scenario']['seed'],
                          target=[case['target']['range_km'],case['target']['speed_mps']],v=curves))
    for x,y in zip(primary['records'],shadow['records'],strict=True):
        check(x['task']==y['task'],'different scenarios')
        p=x['results'];s=y['results']
        add(x['task'],[p['base'],p['direction'],p['network'],p['ridge'],s['network'],s['ridge']])
    for group in extra['records']:
        p=group['results']
        add(group['task'],[p[k] for k in ('base','main_direction','main_network','main_ridge',
                                          'shadow_network','shadow_ridge')])
    check(len(items)==len({x['seed'] for x in items})==24,'coverage')
    payload=json.dumps(items,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    html=(Path(__file__).with_name("view.html")).read_text(encoding="utf-8")
    (d/'逐例对比.html').write_text(html.replace('__RECORDS__',payload),encoding='utf-8')


if __name__=='__main__':
    document(Path(sys.argv[1]))
