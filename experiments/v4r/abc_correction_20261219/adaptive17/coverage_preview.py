"""Export the first task list and a protocol schematic without simulating flights."""
import csv
from collections import Counter
import io
import json
from pathlib import Path
import sys

from . import coverage_design as p
from .contract import digest,check


def preview(folder):
    folder.mkdir(parents=True,exist_ok=True)
    points=p.sample(p.depths(),1,'fit',prior=p.PRIOR)
    counts=Counter(x['cell'] for x in points)
    check(counts==p.allocate(p.depths(),1,'fit',p.PRIOR),'invalid initial targets')
    fields=['case_id','L2_seed','cell','tile','range_km','speed_mps']
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    for x in points:
        case=x['case']
        writer.writerow(dict(case_id=case['case_id'],L2_seed=case['scenario']['seed'],
                             **{k:x[k] for k in fields[2:]}))
    plan=dict(design=p.SPEC,round1_by_region=counts,round1_sha256=digest(points),
              description='Sampling only. No training, evaluation or simulator calls.')
    for name,raw in [('round1_fit.csv',stream.getvalue().encode()),
                     ('sampling_design.json',(json.dumps(plan,sort_keys=True,indent=2)+'\n').encode())]:
        path=folder/name
        if path.exists():
            check(path.read_bytes()==raw,'existing preview differs')
        else:
            with path.open('xb') as f:f.write(raw)
    return points


def plot(folder,points):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    plt.rcParams.update({'font.family':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']
                         if sys.platform!='win32' else ['Microsoft YaHei'],
                         'pdf.fonttype':42,'svg.fonttype':'path','text.color':'#16374F',
                         'axes.labelcolor':'#16374F','xtick.color':'#294656','ytick.color':'#294656'})
    fig,axes=plt.subplots(1,2,figsize=(13.5,6.85),sharey=True)
    fig.subplots_adjust(left=.075,bottom=.22,right=.97,top=.88,wspace=.105)
    keys=['center','axis','1','2','3','closed']
    colors=dict(zip(keys,['#21557E','#8FBDCC','#237F7A','#70B7AB','#C2E0D7','#F0F3F6']))
    a,b,u,v=p.BOUNDS
    for j,ax in enumerate(axes):
        ax.set(xlim=(a,b),ylim=(u,v))
        ax.set_xticks([a,2225,2250,2275,b],[str(x) for x in [a,2225,2250,2275,b]])
        ax.set_yticks([1325,1350,1375,1400,1425,1450,1475,1500,1525,1550,1575])
        ax.tick_params(axis='both',length=2,pad=6,labelsize=10)
        ax.set_xlabel('目标航程 / km',fontsize=12,labelpad=7)
        ax.set_title(['首轮拟合任务分布（320 个）','四角逐层开放规则（规划示意）'][j],fontsize=15,pad=15,weight='bold')
        for edge in ax.spines.values():edge.set_color('#ADBEC8')
        for tile,data in p.TILES.items():
            x,x2,y,y2=data['bounds']
            k=data['cell']
            d=p.CELLS[k]['direction']
            depth=p.CELLS[k]['depth']
            color='center' if not depth else 'axis' if d in p.SIDES else str(depth)
            if not j and k not in p.active(p.depths()):color='closed'
            ax.add_patch(Rectangle((x,y),x2-x,y2-y,fc=colors[color],ec='white',lw=.95))
            if j and d in p.CORNERS:
                ax.text((x+x2)/2,(y+y2)/2,str(depth),ha='center',va='center',fontsize=12,
                        color='white' if depth==1 else '#18464A',weight='bold')
    axes[0].set_ylabel('目标末速 / (m/s)',fontsize=12,labelpad=7)
    for core in (False,True):
        pts=[r for r in points if (r['cell'] in p.CENTER)==core]
        axes[0].scatter([r['range_km']for r in pts],[r['speed_mps'] for r in pts],
                        s=9,facecolor='#FFFFFF' if core else '#19425B',linewidth=0,zorder=3)
    for x,y,txt in [(2250,1450,'中心区'),(2206.25,1450,'短航程'),(2293.75,1450,'长航程'),
                    (2250,1537.5,'高末速'),(2250,1362.5,'低末速')]:
        axes[1].text(x,y,txt,ha='center',va='center',fontsize=12,weight='bold',
                     color='white' if txt=='中心区' else '#12374B',
                     bbox=dict(facecolor=colors['center' if txt=='中心区' else 'axis'],ec='none',pad=3))
    legend=[Patch(fc=colors[k],label=s) for k,s in zip(keys,
        ['中心区','轴向区域','角部第 1 层','角部第 2 层','角部第 3 层','首轮未开放'])]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.52,.02),ncol=6,frameon=False,
               handlelength=1.4,columnspacing=1.7,fontsize=11)
    for ext in ('png','pdf','svg'):
        fig.savefig(folder/('coverage_plan.'+ext),dpi=210)
    fig.savefig(folder/'coverage_view.png',dpi=100)
    plt.close(fig)


if __name__=='__main__':
    out=Path(sys.argv[1])
    pts=preview(out)
    plot(out,pts)
    print('ROUND1_FIT',len(pts),digest(pts))
