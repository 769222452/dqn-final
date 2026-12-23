"""Publication exports. Panel denominators, axes and units are explicit."""
from .audit import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
ink='#173E60';blue='#46759B';teal='#117E7D';gold='#AC512E';pale='#DFE8EE';text='#253F54'
fp=Path(os.environ.get('GATES17_FONT','C:/Windows/Fonts/msyh.ttc'))
font_manager.fontManager.addfont(str(fp))
mpl.rcParams.update({'font.family':font_manager.FontProperties(fname=str(fp)).get_name(),'axes.unicode_minus':False,
 'font.size':10,'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':'#B7C6D0','axes.labelcolor':text,'text.color':text,'xtick.color':text,'ytick.color':text,
 'xtick.major.size':3,'ytick.major.size':0,'axes.titlelocation':'left','axes.titlepad':12,'axes.titlesize':11,'axes.titleweight':'bold','axes.titlecolor':ink})
def save_fig(fig,name):
    for suffix in ('png','pdf','svg'):
        path=R/(name+'.'+suffix)
        if not path.exists():fig.savefig(path,dpi=196,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
def columns(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
from matplotlib.patches import Rectangle
def scatter():
    rows=read('probe_detail.csv')
    groups=[('init','初始升力','#4876A0','o'),('shape','零档排序','#9785B3','^'),('q','分段动压参数',teal,'s'),
            ('end','后段制动','#C27835','v'),('joint','联合调节','#516479','D'),('ref','原策略','#AA3F3A','*')]
    fig,axs=plt.subplots(1,3,figsize=(11.8,4.5),sharey=True)
    xlim=[-45,10];ylim=[-110,100]
    pts=[r for r in rows if int(r['seed'])in CORE[:3]and r['normalized_error']]
    xlim=[min(xlim[0],np.floor(min(float(r['dd'])for r in pts)/10)*10-2),max(xlim[1],max(float(r['dd'])for r in pts)+3)]
    ylim=[min(ylim[0],min(float(r['dv'])for r in pts)-7),max(ylim[1],max(float(r['dv'])for r in pts)+8)]
    handles=[]
    for col,(k,ax)in enumerate(zip(CORE,axs)):
        ax.set(xlim=xlim,ylim=ylim,xlabel='航程误差 / km')
        if col==0:ax.set_ylabel('末速误差 / (m/s)')
        ax.grid(color='#E5EBEE',lw=.6,zorder=-4);ax.set_axisbelow(True)
        ax.axhline(0,lw=.8,color='#abb9c5');ax.axvline(0,lw=.8,color='#abb9c5')
        box=Rectangle((-5,-25),10,50,ec='#22837E',fc='#D5EEE6',lw=1.4,zorder=-1)
        ax.add_patch(box)
        matched=[r for r in pts if int(r['seed'])==k]
        hits=sum(int(r['hit'])for r in matched)
        ax.set_title(f'案例 {str(k)[-3:]}     {hits} / 150 命中')
        for u,name,color,mkr in groups:
            part=[r for r in matched if r['group']==u]
            base=u=='ref'
            p=ax.scatter([float(r['dd'])for r in part],[float(r['dv'])for r in part],s=165 if base else 23,
                       c=color,edgecolor='white',lw=.55,marker=mkr,alpha=1 if base else .8,zorder=10 if base else 3)
            if col==0:handles.append(p)
    fig.legend(handles+[box],[x[1]for x in groups]+['联合容差'],ncol=7,loc='lower center',frameon=False,fontsize=9,
           columnspacing=1.2,handletextpad=.45)
    fig.subplots_adjust(top=.88,bottom=.22,wspace=.12,left=.07,right=.99)
    save_fig(fig,'probes')
def comparison():
    e=load(R/'summary.json')
    arms=[a for a in e['arms']if a['panel']=='replication']
    labels={'ref':'仅改零档','w2':'另改 0.2 档','keep':'连续请求时保持','gate':'按风险启停','energy':'分段联合调节'}
    names=[labels[a['arm']]for a in arms]
    colors=[ink,blue,'#7D91AB',teal,gold][:len(arms)]
    fig,axs=plt.subplots(1,3,figsize=(11.5,3.25),gridspec_kw={'width_ratios':[1.2,1.25,1.25]},layout='constrained')
    y=np.arange(len(arms))
    ax,b,d=axs
    for h in axs:
        h.set_yticks(y,labels=names if h is ax else ['']*len(arms))
        h.set_ylim(len(arms)-.5,-.5)
        h.set_axisbelow(True);h.xaxis.grid(color=pale,lw=.8)
    for i,(a,col)in enumerate(zip(arms,colors)):
        ax.barh(i,240-a['hits'],color=col,height=.42)
        ax.text(240-a['hits']+.2,i,str(240-a['hits']),va='center')
        d.barh(i,a['switches'],color=col,height=.42)
        d.text(a['switches']+.5,i,f"{a['switches']:.2f}",va='center')
        if i==0:
            b.text(0,i,'基准',ha='center',va='center',bbox=dict(fc='white',ec='none'),fontsize=9);continue
        x=next(p for p in e['pairs'] if p['panel']=='replication'and p['arm']==a['arm']and p['vs']=='ref')
        b.plot([x['lo'],x['hi']],[i,i],color=col,lw=2.3)
        b.plot(x['pp'],i,'o',ms=7,c=col,markeredgecolor='white')
    b.axvline(0,color='#647D8D',ls='--',lw=.9,zorder=0)
    ax.set_xlim(0,max(6,max(240-a['hits']for a in arms)+2))
    d.set_xlim(0,max(a['switches']for a in arms)*1.25)
    ax.set_title('未命中数（共 240 例）');b.set_title('命中率差及 95% 区间');d.set_title('平均构型切换次数')
    ax.set_xlabel('例');b.set_xlabel('百分点');d.set_xlabel('次 / 架次')
    save_fig(fig,'replication')
def zoom():
    fig,ax=plt.subplots(figsize=(9.4,4.4),layout='constrained')
    box=Rectangle((-5,-25),10,50,ec=teal,fc='#DCF2EF',lw=1.3,zorder=-1)
    ax.add_patch(box)
    ax.set_axisbelow(True);ax.grid(color='#E5EBEE',lw=.6,zorder=-4)
    ax.axvline(0,c='#9CAFB8',lw=.8);ax.axhline(0,c='#9CAFB8',lw=.8)
    for i,(k,col)in enumerate(zip(CORE,[ink,teal,gold])):
        def here(m):
            a=get(m,k)['row']
            return (a['dD_km'],a['dV_mps'])
        a=here('zero');b=here('p116')
        ax.scatter(*a,marker='o',facecolor='white',edgecolor=col,lw=1.8,s=60,zorder=5)
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',color=col,lw=1.6,shrinkA=5,shrinkB=6))
        ax.scatter(*b,marker='D',c=col,edgecolor='white',lw=1.2,s=70,zorder=6)
        ax.annotate(str(k)[-3:],a,xytext=(8,4),textcoords='offset points',color=col,fontweight='bold')
        ax.annotate(f'{b[0]:+.2f}, {b[1]:+.2f}',b,xytext=[(8,-14),(-17,-13),(-12,-16)][i],ha=['left','right','right'][i],textcoords='offset points',color=col,fontsize=9)
    ax.set(xlim=(-21,6),ylim=(-30,70),xlabel='航程误差 / km',ylabel='末速误差 / (m/s)')
    ax.set_xticks(range(-20,6,5))
    ax.legend([Line2D([],[],color=ink,ls='',marker='o',mfc='white'),Line2D([],[],color=ink,ls='',marker='D'),box],
         ['仅改零档','分段联合调节','联合容差'],ncol=3,loc='lower left',frameon=False,fontsize=9)
    save_fig(fig,'case_comparison')
if __name__=='__main__':scatter();zoom();comparison()