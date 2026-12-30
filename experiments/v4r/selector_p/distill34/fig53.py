"""The full discordance set in development. Paired observed data only."""
from figures34 import *
from matplotlib.lines import Line2D
import datetime
from pathlib import Path

def graph():
    z=readt(D/'reports/disagreement53.csv')
    check([r['group']for r in z]==['development']*5+['focus_dev'],'discordances changed')
    check(all(abs(float(r[k+'_v']))<=25 for r in z for k in ['rule','learned']),'speed during comparison')
    fig=plt.figure(figsize=(13.9,5.85))
    fig.text(.031,.94,'计划改变后，实际飞行何时分化？',fontsize=19,weight='bold')
    fig.text(.031,.869,'强规则与回报选择器给出不同命中结果的全部开发任务。两种策略均保留原学生与开局蒸馏。',fontsize=11,color=GREY)
    fig.text(.974,.936,'开发数据    /    未用于最终确认',ha='right',fontsize=11,color=GREY)
    gs=fig.add_gridspec(1,3,left=.15,right=.967,bottom=.234,top=.705,wspace=.14,width_ratios=[1.24,1.,.90])
    a,b,c=[fig.add_subplot(gs[0,i]) for i in range(3)]
    for ax in [a,b,c]:
        ax.set_ylim(-.50,5.65)
        ax.spines['left'].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(axis='x',length=0,pad=6,labelsize=10)
        ax.grid(axis='x',color='#E7EFF3',lw=.75)
        for j in range(1,6):ax.axhline(j-.5,color=LIGHT,lw=1.2 if j==1 else .6,ls='--'if j==1 else '-',zorder=0)
    a.set_title('首次差异发生时刻  /  s',pad=13,fontsize=12)
    a.set_xlim(535,983);a.set_xticks([576,672,768,864,960])
    b.set_xlim(-11.5,8.35);b.set_xticks([-10,-5,0,5])
    c.set_xlim(-30,30);c.set_xticks([-25,0,25])
    for ax,title,lim in [(b,'航程误差  /  km',5),(c,'末速误差  /  m/s',25)]:
        ax.set_title(title,pad=13,fontsize=12)
        ax.axvspan(-lim,lim,fc='#E7F4F1',zorder=-3)
        for side in (-lim,lim):ax.axvline(side,color='#80BDB0',lw=.95,zorder=-1)
        ax.axvline(0,color='#BCCDD5',lw=.85)
    for i,r in enumerate(z):
        y=5-i
        won=int(r['learned_hit'])
        co=TEAL if won else RUST
        ann='新增' if won else '失守'
        a.text(-.066,y,r['seed']+'   '+ann,ha='right',va='center',color=co,fontsize=10.1,transform=a.get_yaxis_transform())
        x0,x1,x2=[int(r[k])for k in ('plan','state','shape')]
        a.plot([x0,x1,x2],[y+.235,y,y-.235],color='#94ABBD',lw=1.)
        a.scatter(x0,y+.235,marker='o',facecolor='white',edgecolor=BLUE,s=35,lw=1.2,zorder=3)
        a.scatter(x1,y,marker='D',color=BLUE,s=24,zorder=3)
        a.scatter(x2,y-.235,marker='s',color=GOLD,s=24,zorder=3)
        a.text(max(x0,x1,x2)+12,y,str(x0)if x0==x1==x2 else f'{x0} / {x1} / {x2}',ha='left',va='center',fontsize=9.1)
        for ax,metric in [(b,'d'),(c,'v')]:
            before,after=(float(r[n+'_'+metric]) for n in ('rule','learned'))
            ax.plot([before,after],[y,y],color='#95ABB5',lw=1.8)
            ax.scatter(before,y,s=51,fc='white',ec=NAVY,lw=1.35,zorder=3)
            ax.scatter(after,y,s=46,fc=co,ec='white',lw=.75,zorder=4)
            if metric=='d':
                align='left' if after<-7 else 'right' if after>4 else 'center'
                ax.text(after,y+.157,f'{after:+.2f}',va='bottom',ha=align,fontsize=9.3,color=co,weight='bold')
    a.text(-.066,1.09,'任务编号    结果',ha='right',va='center',fontsize=11.3,weight='bold',transform=a.transAxes)
    legend=[Line2D([],[],ls='',marker=mark,mfc=face,mec=edge,ms=6.8,label=name)for mark,face,edge,name in
            [('o','white',BLUE,'计划'),('D',BLUE,BLUE,'飞行状态'),('s',GOLD,GOLD,'构型指令'),('o','white',NAVY,'强规则'),
             ('o',TEAL,TEAL,'回报选择器新增命中'),('o',RUST,RUST,'回报选择器失守')]]
    legend.append(Patch(facecolor='#E7F4F1',edgecolor='#80BDB0',label='容差范围'))
    fig.legend(handles=legend,loc='lower left',bbox_to_anchor=(.025,.080),ncol=7,frameon=False,columnspacing=1.63,
               handletextpad=.34,fontsize=10)
    fig.text(.031,.024,'前五行来自 272 例普通开发任务，末行来自 112 例长航程低末速任务。时刻依次对应计划、状态、构型指令。状态按 3 秒积分段的起点标记。',fontsize=10,color=GREY)
    return fig

def export(preview=False):
    f=graph()
    if preview:
        f.savefig(os.environ['FIGURE_PREVIEW'],dpi=110,facecolor='white')
    else:
        for ext in ('png','pdf'):
            tmp=io.BytesIO()
            meta={'CreationDate':datetime.datetime(2026,12,30,tzinfo=datetime.timezone.utc)} if ext=='pdf'else {}
            f.savefig(tmp,format=ext,dpi=205,bbox_inches='tight',pad_inches=.15,facecolor='white',metadata=meta)
            atom(D/'figures'/('discordance53.'+ext),tmp.getvalue())
    plt.close(f)
if __name__=='__main__':export('--preview' in sys.argv)
