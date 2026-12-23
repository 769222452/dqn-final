"""Use same scales for paired arms and preserve every role including failures."""
from .metrics import *
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
import matplotlib as mpl
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
fp=Path(os.environ.get('RELAY17_FONT','C:/Windows/Fonts/msyh.ttc'))
font_manager.fontManager.addfont(str(fp))
navy='#254967';teal='#007C7B';gold='#B86538';txt='#1B354B';light='#DBE4E9';steel='#8CA1B2'
mpl.rcParams.update({'font.family':font_manager.FontProperties(fname=str(fp)).get_name(),'axes.unicode_minus':False,
        'font.size':11,'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.edgecolor':'#A1AEBB','axes.labelcolor':txt,'text.color':txt,'xtick.color':txt,'ytick.color':txt})
def write(fig,name):
    for f in ('pdf','png','svg'):
        p=R/(name+'.'+f)
        if not p.exists():fig.savefig(p,bbox_inches='tight',dpi=175,pad_inches=.15)
    plt.close(fig)
def outcome():
    a=rows('dev');xx=sorted([r for r in a if r['role']=='final' and (not r['base_hit']or not r['hit'])],key=lambda r:r['k'])
    yn=np.arange(len(xx))
    fig,axes=plt.subplots(1,2,figsize=(12,7.7),sharey=True)
    for i,(col,unit,lbl,tol)in enumerate([('dD','km','航程误差',5),('dV','m/s','末速误差',25)]):
        ax=axes[i]
        ax.axvspan(-tol,tol,color='#DDF1ED',zorder=0)
        ax.axvline(0,c=teal,alpha=.38,lw=.8)
        ax.set_axisbelow(True);ax.grid(axis='y',c=light,lw=.6)
        for j,z in enumerate(xx):
            h,q=z['base_'+col],z[col]
            clr=teal if z['hit']else gold if z['base_hit']else navy
            if z['failed']:
                ax.scatter([h],[j],s=45,facecolor='white',edgecolor=steel,lw=1.5,zorder=2)
                ax.text(.025,j,'中断',transform=ax.get_yaxis_transform(),va='center',color=gold,fontsize=9)
                continue
            ax.plot([h,q],[j,j],color=steel,lw=1.3)
            ax.scatter([h],[j],s=62,facecolor='white',edgecolor=steel,lw=1.6,zorder=2)
            ax.scatter([q],[j],s=22,c=clr,zorder=3)
        ax.set_yticks(yn,[code(z['k'])for z in xx]);ax.tick_params(axis='y',length=0,pad=8)
        ax.set_xlabel(lbl+' / '+unit,labelpad=8)
        ax.set_ylim(len(yn)-.3,-.7)
    axes[0].set_ylabel('开发任务编号',labelpad=14)
    leg=[Line2D([],[],color='none',marker='o',ms=s,markerfacecolor=c,markeredgecolor=e,label=l)for l,c,e,s in
         [('原策略','white',steel,8),('新增命中',teal,teal,6),('仍未命中',navy,navy,6),('原命中转失败',gold,gold,6)]]
    leg.append(Patch(color='#DDF1ED',label='单项合格区间'))
    fig.legend(handles=leg,loc='upper center',ncol=5,frameon=False,bbox_to_anchor=(.5,.993))
    fig.subplots_adjust(wspace=.07,top=.91)
    write(fig,'开发集误差配对')
def heat():
    per=read_csv(R/'原19例证据矩阵.csv')
    for r in per:
        r['k']=int(r['k']);r['final']=r['final']=='True';r['hits']=int(r['hits'])
    q=rows('diagnostic')
    d={r['role']:{}for r in q}
    for r in q:d[r['role']][r['k']]=r
    fig,(a,b)=plt.subplots(1,2,figsize=(13,7),gridspec_kw=dict(width_ratios=[4,39]))
    imgs=[[[2 if test else 0 for test in [r['old_plan'],r['old_direct'],r['final'],r['hits']]] for r in per],
      [[2 if z['hit'] else 1 if z['failed']else 0 for z in [d[m][r['k']]for m in sorted(d)]]for r in per]]
    for ax,data in zip([a,b],imgs):
        ax.imshow(data,aspect='auto',cmap=ListedColormap(['#E0E9EE',gold,teal]),vmin=0,vmax=2,interpolation='nearest')
        ax.set_xticks(np.arange(len(data[0])+1)-.5,minor=True);ax.set_yticks(np.arange(len(data)+1)-.5,minor=True)
        ax.grid(which='minor',c='white',lw=1.2);ax.tick_params(which='both',length=0)
        for sp in ax.spines.values():sp.set_visible(False)
    a.set_yticks(range(len(per)),[code(r['k'])for r in per]);a.set_ylabel('原策略未命中的开发任务',labelpad=13)
    a.set_xticks(range(4),['历史高层','历史低层','本轮策略','本轮诊断'],rotation=56,ha='right',fontsize=9)
    b.set_yticks([]);b.set_xticks(range(len(d)),[m[1:]for m in sorted(d)],fontsize=8)
    b.set_xlabel('干预编号',labelpad=10)
    for i,j,name in [(0,2,'初值'),(2,11,'0 s 选形'),(11,20,'192 s 选形'),(20,29,'528 s 选形'),(29,33,'反馈'),(33,39,'912 s 选形')]:
        if i>0:b.axvline(i-.5,c=steel,lw=1)
        b.text((i+j-1)/2,1.017,name,transform=b.get_xaxis_transform(),ha='center',va='bottom',fontsize=9.5,color=navy)
    fig.legend(handles=[Patch(color=c,label=l)for l,c in [('找到命中轨迹',teal),('未找到命中轨迹','#E0E9EE'),('中断或越限',gold)]],
             loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.02))
    fig.subplots_adjust(wspace=.035,top=.91,bottom=.13)
    write(fig,'任务证据矩阵')
if __name__=='__main__':
    for f in sys.argv[1:]:dict(pair=outcome,heat=heat)[f]()
