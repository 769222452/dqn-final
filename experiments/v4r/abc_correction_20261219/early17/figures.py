"""Figures use whole scenarios and clearly distinguish the paired repeat panel."""
from .analysis import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

ink='#183956';teal='#077C78';gold='#B25B2A';steel='#5A7792';pale='#E6EDF2';text='#263F54'
fp=Path(os.environ.get('EARLY17_FONT','C:/Windows/Fonts/msyh.ttc'))
font_manager.fontManager.addfont(str(fp))
mpl.rcParams.update({'font.family':font_manager.FontProperties(fname=str(fp)).get_name(),'axes.unicode_minus':False,
 'font.size':10,'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':'#B7C6D0','axes.labelcolor':text,'text.color':text,
 'xtick.color':text,'ytick.color':text,'axes.titleweight':'bold'})
def savefig(fig,file):
    for ext in ['png','pdf','svg']:
        p=R/(file+'.'+ext)
        if not p.exists():fig.savefig(p,bbox_inches='tight',pad_inches=.16,dpi=190)
    plt.close(fig)
def comparisons():
    info=load(R/'results.json')['panels']
    labels={'base':'原 ARS','previous':'上轮策略','constant':'固定时间窗口','final':'本轮策略'}
    colors={'base':steel,'previous':'#436084','constant':'#A97745','final':teal}
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12.4,4.45),gridspec_kw={'width_ratios':[1.3,1]})
    ax.set_axisbelow(True);ax.grid(axis='y',color=pale);ax.set_ylim(0,110);ax.set_yticks(range(0,101,20))
    ax.set_ylabel('任务命中率 / %')
    ax.axhline(95,color=gold,linestyle=(0,(3,4)),lw=.95,zorder=0)
    tags=['hold','dev','repeat'];names=['内部验证','原开发集','新目标复核']
    points=[]
    for j,s in enumerate(tags):
        a=info[s]['stats']
        roles=[m for m in labels if m in a]
        for i,m in enumerate(roles):
            x=j+(i-(len(roles)-1)/2)*.21;y=a[m]['pct']
            ax.bar([x],[y],color=colors[m],width=.18)
            ax.text(x,y+1.2,str(a[m]['hits']),ha='center',va='bottom',fontsize=9.7,fontweight='bold')
        for m in ('base','previous','constant'):
            if m in roles:points.append((j,m,info[s]['pairs'][m]))
    ax.set_xticks(range(3),[name+'（'+str(info[tag]['stats']['base']['n'])+' 例）'for tag,name in zip(tags,names)])
    ax.set_title('命中率与命中数',pad=15)
    ax.legend(handles=[Patch(color=colors[m],label=labels[m]) for m in labels]+[Line2D([0],[0],ls='--',lw=1,c=gold,label='95%')],ncol=5,
              loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,handlelength=1.2,columnspacing=.96,fontsize=9)
    bx.axvline(0,color=steel,lw=1,ls='--');n=len(points);ticks=[]
    for i,(j,m,q)in enumerate(points):
        y=n-i;v=q['pp'];lo,hi=q['ci_pp'];cl=colors[m]
        ticks.append(names[j]+'  ·  '+labels[m])
        bx.hlines(y,lo,hi,color=cl,lw=2);bx.scatter([v],[y],s=46,c=cl,edgecolor='white',lw=.7,zorder=3)
        bx.text(hi+.75,y,f'{v:+.1f}',ha='left',va='center',fontsize=9.5)
        if i in [2,5]:bx.axhline(y-.5,color=pale,lw=1)
    bx.set_yticks(range(n,0,-1),ticks);bx.tick_params(axis='y',length=0,pad=8)
    bx.set_ylim(.35,n+.65);bx.margins(x=.17);bx.set_xlim(right=max(s[2]['ci_pp'][1]for s in points)+5.5)
    bx.set_xlabel('命中率配对差 / 百分点');bx.set_title('本轮策略相对各对照的变化及 95% 区间',pad=15)
    fig.subplots_adjust(wspace=.53)
    savefig(fig,'命中率与配对差')
def windows():
    y=rows('baseline')
    a=rows('actions')
    z={(r['k'],r['role']):r for r in a}
    ordk=sorted([r for r in y if not r['hit']],key=lambda i:i['dD'])
    x=[r['k']for r in ordk];m=list(ACTIONS)
    matrix=np.array([[int(z[k,j]['hit']) if not z[k,j]['failed'] else 2 for j in m]for k in x])
    fig,(ax,bx)=plt.subplots(2,1,figsize=(11.4,8.2),sharex=True,gridspec_kw={'height_ratios':[1,3.5]})
    rescue=matrix.astype(int)==1
    lose=np.array([sum(r['role']==j and r['base_hit'] and not r['hit']for r in a)for j in m])
    ax.bar(np.arange(len(m)),rescue.sum(0),color=teal,width=.75)
    ax.bar(np.arange(len(m)),-lose,color=gold,width=.75);ax.axhline(0,color=ink,lw=.75)
    ax.set_ylabel('案例数');ax.tick_params(axis='x',bottom=False)
    ax.legend(handles=[Patch(color=teal,label='救回'),Patch(color=gold,label='损失')],loc='lower left',ncol=2,bbox_to_anchor=(0,1),frameon=False,borderaxespad=0)
    for j,(start,n)in enumerate(ACTIONS.values()):
        if j>0 and ACTIONS[m[j-1]][0]!=start:
            ax.axvline(j-.5,color='#B4C3D3',lw=1);bx.axvline(j-.5,color='white',lw=3)
    bx.imshow(matrix,aspect='auto',interpolation='nearest',vmin=0,vmax=2,cmap=ListedColormap([pale,teal,gold]))
    bx.set_xticks(np.arange(len(m)),[f'{t}\n{n}'for t,n in ACTIONS.values()],fontsize=9)
    bx.set_xlabel('干预起点（上）与持续时长（下） / s',labelpad=10)
    bx.set_yticks(np.arange(len(x)),[f'{k%1000:03}'for k in x],fontsize=9)
    bx.set_ylabel('原策略未命中的训练任务编号')
    bx.set_xticks(np.arange(-.5,len(m)),minor=True);bx.set_yticks(np.arange(-.5,len(x)),minor=True)
    bx.grid(which='minor',color='white',lw=.9);bx.tick_params(which='both',length=0)
    bx.legend(handles=[Patch(color=teal,label='命中'),Patch(color=pale,label='飞完未命中'),Patch(color=gold,label='中断')],
             loc='lower right',bbox_to_anchor=(1,1),ncol=3,frameon=False,borderaxespad=.2)
    fig.subplots_adjust(hspace=.31)
    savefig(fig,'训练窗口与命中')
if __name__=='__main__':
    comparisons();windows()
