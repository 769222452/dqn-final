from analyse import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
def draw():
    s=read(HOME/'summary.json')
    rows=list(csv.DictReader((HOME/'paired_results.csv').open(encoding='utf-8-sig')))
    q=s['v8']['groups'];z=s['teacher']['groups']
    fonts={x.name for x in fm.fontManager.ttflist}
    ink='#1F3A55';blue='#296797';teal='#188579';slate='#597189';orange='#BE5E31';muted='#CED9E2'
    mpl.rcParams.update({'font.family':next(x for x in ('Microsoft YaHei','Noto Sans CJK SC','SimHei') if x in fonts),'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A7BCC9','axes.labelcolor':ink,'xtick.color':slate,'ytick.color':slate,'pdf.fonttype':42,'axes.axisbelow':True,'axes.titleweight':'bold','axes.titlesize':13,'axes.titlecolor':ink,'text.color':ink})
    names=['A  原执行链','B  关闭备用 OCP','C  物理反解＋校正','D  物理反解＋审计']
    fig,(a,b)=plt.subplots(1,2,figsize=(12.1,4.0))
    fig.subplots_adjust(wspace=.51,bottom=.17,top=.79,left=.14,right=.98)
    for ax in [a,b]:
        ax.set(yticks=range(4),yticklabels=names,ylim=(3.6,-.57))
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='x',color='#E1E8EF',lw=.7)
        ax.spines['left'].set_visible(False)
    a.set(xlim=(0,120),xlabel='命中数 / 120',xticks=[0,30,60,90,120])
    a.set_title('冻结 v8 的配对任务',loc='left',pad=30)
    a.text(0,1.035,'相同的 30 个目标与 60 个 L2 扰动场',transform=a.transAxes,color=slate,fontsize=9.5)
    for i,key in enumerate('ABCD'):
        h=q[key]['hits']
        a.barh(i,h,height=.55,color=[slate,blue,teal,'#32536E'][i])
        a.text(h-2,i,f'{h}   ({h/1.2:.1f}%)',color='white',ha='right',va='center',weight='bold',fontsize=10)
    b.set(xlim=(0,12),xlabel='案例数 / 12',xticks=[0,3,6,9,12])
    b.set_title('教师原有的 12 个困难案例',loc='left',pad=30)
    keys=['CERTIFICATION_REJECTED','PHYSICAL_CONSTRAINT_VIOLATION','AERODYNAMIC_MODEL_DOMAIN_EXIT','COMPLETED_MISS']
    labels=['认证拒绝','实际越限','气动域退出','飞完未命中']
    palette=[blue,orange,teal,muted]
    for i,key in enumerate('ABCD'):
        l=0
        for j,k in enumerate(keys):
            n=z[key]['statuses'].get(k,0)
            if not n:continue
            b.barh(i,n,left=l,color=palette[j],height=.55)
            b.text(l+n/2,i,str(n),va='center',ha='center',color=ink if j==3 else 'white',weight='bold')
            l+=n
        assert l==12
    b.legend(handles=[Patch(fc=c,label=lab) for c,lab in zip(palette,labels)],loc='lower left',bbox_to_anchor=(-.01,1.015),frameon=False,handlelength=.9,handletextpad=.38,borderaxespad=0,ncol=4,columnspacing=.75,fontsize=8.75)
    save(fig,'配对命中与教师失败')
    aa={r['case_id']:r for r in rows if r['actor']=='v8' and r['arm']=='A'}
    dd={r['case_id']:r for r in rows if r['actor']=='v8' and r['arm']=='D'}
    result=Counter(); xy=defaultdict(list)
    for k,a in aa.items():
        d=dd[k]
        code=('1' if a['hit']=='True' else '0')+('1' if d['hit']=='True' else '0')
        result[code]+=1
        xy[float(a['target_range_km']),float(a['target_speed_mps'])].append((int(a['scenario']),code))
    assert set(len(v) for v in xy.values())=={4}
    fig,ax=plt.subplots(figsize=(9.7,4.6))
    fig.subplots_adjust(left=.085,right=.98,top=.84,bottom=.15)
    colors={'11':blue,'00':'#C9D5DF','10':orange,'01':teal}
    labels={'11':'两组均命中','00':'两组均未命中','10':'仅原执行链命中','01':'仅纯物理组命中'}
    for p,(k,values) in enumerate(sorted(xy.items())):
        for j,(_,c) in enumerate(sorted(values)):
            ax.scatter(p,j,s=145,marker='s',c=colors[c],edgecolors='none')
    ax.set(xlim=(-.8,len(xy)-.2),ylim=(3.6,-.6),xticks=range(30),yticks=range(4),yticklabels=[1,2,3,4],ylabel='各目标的扰动序号')
    ax.set_xticklabels([f'{d:.1f} / {v:.1f}' for d,v in sorted(xy)],rotation=68,ha='right',fontsize=8)
    ax.set_xlabel('目标航程（km）与末速（m/s）',labelpad=8)
    ax.tick_params(length=0)
    ax.spines[['bottom','left']].set_visible(False)
    ax.legend(handles=[Patch(fc=colors[c],label=f'{labels[c]}  {result[c]}') for c in ['11','00','10','01']],frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.5,1.04))
    save(fig,'逐任务配对变化')
def save(fig,stem):
    for ext in ['png','pdf']:fig.savefig(HOME/(stem+'.'+ext),facecolor='white',dpi=148,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)
if __name__=='__main__': draw()
