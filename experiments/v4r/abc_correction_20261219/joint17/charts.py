"""Evidence plots generated from saved paired records; uses no external data."""
from .protocol import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
families={f.name for f in fontManager.ttflist}
font=next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if f in families)
plt.rcParams.update({'font.family':font,'font.size':10.5,'pdf.fonttype':42,'axes.unicode_minus':False})
inky='#153A5B';sea='#09766F';rust='#B85736';grey='#637B90';pale='#B8C8D6'
def table(name):
    with (ROOT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def emit(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(ROOT/(name+'.'+ext),dpi=206,facecolor='white',bbox_inches='tight',pad_inches=.18)
    if name=='authority':fig.savefig(ROOT/'preview.png',dpi=86,facecolor='white',bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
def authority():
    rows=sorted([r for r in table('authority.csv') if r['base']=='False'],key=lambda r:float(r['D0']))
    pairs=table('pair_audit.csv')
    fig,axes=plt.subplots(1,2,figsize=(12.4,8.85),sharey=True)
    fig.subplots_adjust(left=.076,right=.975,bottom=.102,top=.845,wspace=.095)
    fig.text(.024,.948,'25 个训练未命中任务的短时修正范围',fontsize=18,color=inky,weight='bold')
    fig.legend(handles=[Line2D([],[],color=inky,marker='D',ls='',ms=6,label='原策略 v15'),
                Line2D([],[],color='#9AAFC1',marker='o',ls='',ms=5,label='单次干预后的终点'),
                Line2D([],[],color=sea,marker='o',ls='',ms=7,label='航程和末速同时合格'),
                Patch(facecolor='#DFEEEA',label='单项容差带')],
                frameon=False,ncol=4,bbox_to_anchor=(.014,.926),loc='upper left',fontsize=11)
    for j,ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.axvspan(*([(-5,5),(-25,25)][j]),color='#DFEEEA',zorder=-3)
        ax.axvline(0,c=sea,lw=.8,alpha=.7,zorder=-2)
        ax.grid(axis='y',ls='-',lw=.53,c='#D6E0E6')
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color(pale);ax.tick_params(axis='both',colors=inky,length=0,pad=6)
        ax.set_xlabel(['航程误差 / km','末速误差 / (m/s)'][j],labelpad=10,fontsize=12,color=inky)
        for i,r in enumerate(rows):
            alt=[b for b in pairs if b['k']==r['k']]
            for hit in (False,True):
                values=[float(b[['dD_km','dV_mps'][j]]) for b in alt if (b['hit']=='True')==hit]
                ax.scatter(values,[i]*len(values),s=42 if hit else 16,c=sea if hit else '#9AAFC1',
                            alpha=.90 if hit else .52,edgecolors='none',zorder=4 if hit else 2)
            ax.scatter(float(r[['D0','V0'][j]]),i,s=39,c=inky,marker='D',edgecolors='white',lw=.75,zorder=3)
        ax.set_ylim(len(rows)-.44,-.56)
        if j==0:ax.set_xlim(-99,9);ax.set_xticks([-90,-75,-60,-45,-30,-15,0])
    axes[0].set_yticks(range(len(rows)),[r['k'][-3:] for r in rows],fontsize=10)
    fig.text(.019,.853,'任务号',fontsize=10.5,color=grey)
    emit(fig,'authority')
def comparison():
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.3))
    fig.subplots_adjust(left=.155,right=.98,top=.74,bottom=.18,wspace=.22)
    fig.text(.02,.925,'相对 v15 的配对命中率变化',color=inky,weight='bold',fontsize=17)
    fig.text(.02,.834,'同一任务与扰动配对，横线为按场景重采样的 95% 区间',color=grey,fontsize=11)
    for j,(ax,p) in enumerate(zip(axes,['hold','dev'])):
        ax.axvline(0,color=grey,lw=1,ls='--')
        ax.set_title(['内部验证 · 40 例','开发集 · 120 例'][j],fontsize=12,loc='left',pad=9,color=inky)
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color(pale);ax.tick_params(axis='both',colors=inky,length=0,pad=6)
        ax.set_yticks([0,1,2],['联合优势网络','直接优势网络','历代修正中位数'] if not j else ['','',''])
        extent=[]
        for y,prefix in enumerate(['','control_','consensus_']):
            r=read(ROOT/(prefix+p+'_report.json'))
            low,hi=np.array(r['ci95'][0])*100
            mean=(r['after']-r['before'])/r['n']*100
            extent.extend([abs(low),abs(hi)])
            c0=[inky,sea,grey][y]
            ax.plot([low,hi],[y,y],lw=2.5,color=c0,solid_capstyle='round')
            ax.scatter([mean],[y],s=65,facecolors=c0,edgecolors='white',zorder=3)
            ax.annotate(f"{r['after']}/{r['n']}    {mean:+.2f}",(mean,y),xytext=(0,10),textcoords='offset points',ha='center',color=c0,fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=.8))
        span=max(12.5,max(extent)*1.24)
        ax.set_xlim(-span,span);ax.set_ylim(2.49,-.68)
        ax.set_xlabel('命中率差 / 百分点',color=inky,labelpad=7)
    emit(fig,'paired')
if __name__=='__main__':
    if sys.argv[1:]!=['paired']:authority()
    if sys.argv[1:]!=['authority']:comparison()
