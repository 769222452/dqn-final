"""Development only. Reconcile full reference roles before drawing the two distinct panels."""
from figures34 import NAVY, BLUE, TEAL, GREY, LIGHT, GOLD, RUST, plt, D, read, readt, check, sha, emit
from matplotlib.patches import Rectangle


def source(g,name):
    path=D/'reports'/('eval_'+name+'_'+g)
    proof=read(path/'ledger44.json')
    check(proof['policy']==name and proof['cohort']==g,'cohort')
    for k,h in proof['reports'].items():check(sha((path/k).read_bytes())==h,'receipt')
    rows=readt(path/'outcomes44.csv')
    check(len(rows)==len({r['seed'] for r in rows})==proof['totals']['n'],'rows')
    return rows


def draw_panel(f,x,g,title):
    a=source(g,'timing')
    b=source(g,'physical')
    check(all((r['seed'],r['I'],r['T'])==(s['seed'],s['I'],s['T']) for r,s in zip(a,b,strict=True)),'pairing')
    n=len(a)
    ax=f.add_axes((x,.524,.459,.285))
    ax.set_xlim(0,1.52)
    ax.set_ylim(-.55,3.55)
    ax.axis('off')
    f.text(x,.843,title,fontsize=14.5,weight='bold')
    f.text(x+.45,.843,f'{n} 例',fontsize=13.5,color=GREY,ha='right')
    options=[('原学生',a,'I',BLUE),('全程教师',a,'T',GOLD),('强规则',b,'J','#7B8894'),('新学生',a,'J',TEAL)]
    for y,(label,rows,method,color) in zip((3,2,1,0),options):
        h=sum(int(r[method])for r in rows)
        ax.text(0,y,label,color=color,weight='bold' if method=='J' and rows is a else 'normal',va='center')
        ax.barh(y,.82,left=.28,color='#EDF2F5',height=.47)
        ax.barh(y,.82*h/n,left=.28,color=color,height=.47)
        ax.text(1.155,y,f'{h} 次',color=color,ha='left',va='center',fontsize=10.8)
        ax.text(1.49,y,f'{100*h/n:.1f}%',ha='right',va='center',weight='bold',fontsize=11.2,color=color)
    ax=f.add_axes((x,.116,.454,.333))
    ax.set_xlim(0,1.0)
    ax.set_ylim(-.5,4.45)
    ax.axis('off')
    ax.text(0,4,'按原学生和教师的成败分组',va='center',color=NAVY,weight='bold',fontsize=11.3)
    ax.text(.765,4,'新学生命中',color=GREY,ha='right',va='center',fontsize=10.3)
    ax.text(.99,4,'未命中',color=GREY,ha='right',va='center',fontsize=10.3)
    for i,(p,lab) in enumerate([('11','双方都成功'),('10','只有原学生成功'),('01','只有教师成功'),('00','双方都失败')]):
        group=[r for r in a if r['pair']==p]
        m=len(group)
        h=sum(int(r['J'])for r in group)
        y=3-i
        if i%2==0:ax.add_patch(Rectangle((0,y-.45),1,.9,color='#F1F6F8',ec='none',zorder=-1))
        ax.text(.013,y,lab,fontsize=10.7,va='center',color=NAVY)
        ax.text(.765,y,f'{h} / {m}' if m else '无此类任务',fontsize=11,va='center',ha='right',
                color=TEAL if m else GREY,weight='bold' if m else 'normal')
        ax.text(.99,y,str(m-h) if m else '—',va='center',ha='right',
                color=RUST if m>h and p!='00' else NAVY if m else GREY)


def make():
    f=plt.figure(figsize=(12.8,6.5))
    f.text(.035,.943,'新学生保住了哪些任务，又多完成了哪些？',fontsize=18.5,weight='bold')
    f.text(.97,.949,'开发集  /  已参与模型选择',color=GREY,fontsize=11.4,ha='right')
    draw_panel(f,.035,'development','均衡开发集   ·   136 格')
    draw_panel(f,.526,'focus_dev','长航程、低末速专项   ·   14 格')
    for y in (.903,.488,.088):
        f.add_artist(plt.Line2D([.035,.977],[y,y],transform=f.transFigure,color=LIGHT,lw=.87))
    f.text(.035,.028,'同一目标与 L2 扰动下，各策略独立完成仿真。新学生在飞行中不调用教师。两组任务分开统计。',fontsize=10.5,color=GREY)
    return f


if __name__=='__main__':emit(make(),'development56')
