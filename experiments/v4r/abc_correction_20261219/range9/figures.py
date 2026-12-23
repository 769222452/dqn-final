"""Paper-size vector views and high-resolution screen copies of the post hoc comparisons."""
from .explain import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
font=Path(os.environ.get('RANGE9_FONT','C:/Windows/Fonts/msyh.ttc'))
font_manager.fontManager.addfont(str(font))
name=font_manager.FontProperties(fname=str(font)).get_name()
navy='#184974';cyan='#00857E';ink='#1B354D';mist='#DBF1EC';grey='#90A7B8';pale='#DBE4EC'
mpl.rcParams.update({'font.family':name,'font.size':11,'svg.fonttype':'path','pdf.fonttype':42,
   'axes.unicode_minus':False,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,
   'text.color':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grey})
def output(fig,stem):
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/(stem+'.'+ext),dpi=210,facecolor='white',bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def pairs(hard):
    fig,axes=plt.subplots(1,2,figsize=(11.4,5.7))
    fig.subplots_adjust(wspace=.16,top=.88,bottom=.15)
    for j,(ax,field,tol,ticks,xlim,xlabel)in enumerate(zip(axes,['dD_km','dV_mps'],[5,25],
            [[-40,-30,-20,-10,0,5],[-60,-40,-25,0,25,40,60,80]],
            [(-45,7),(-70,94)],['航程误差 / km','末速误差 / (m/s)'])):
        ax.axvspan(-tol,tol,fc=mist,zorder=0)
        ax.axvline(0,c='#8BB2B1',lw=.9)
        for k,r in enumerate(hard):
            v=r['ars_'+field];z=r['best_'+field]
            ax.axhline(k,lw=.6,c=pale,zorder=-1)
            ax.plot([v,z],[k,k],color=grey,lw=1.8,zorder=1)
            ax.scatter(v,k,edgecolor=navy,s=66,lw=1.8,fc='white',zorder=2)
            ax.scatter(z,k,c=cyan,s=34,marker='D',edgecolor='white',lw=.6,zorder=3)
        ax.set(xticks=ticks,xlim=xlim,yticks=range(len(hard)),yticklabels=[f"{r['seed']%1000:03}"for r in hard],
               xlabel=xlabel,ylim=(len(hard)-.5,-.5))
        ax.xaxis.labelpad=9;ax.tick_params(axis='y',length=0,pad=8)
        ax.spines['left'].set_visible(False)
        for k,tick in enumerate(ax.get_yticklabels()):
            if hard[k]['hit_paths']:tick.set(color=cyan,weight='bold')
    fig.legend(handles=[Line2D([],[],ls='',mfc='white',mec=navy,mew=1.6,marker='o',markersize=8,label='当前冻结策略'),
                 Line2D([],[],ls='',color=cyan,marker='D',markersize=7,label='逐例事后最接近目标的完整轨迹'),
                 Patch(facecolor=mist,label='单项容差范围')],ncol=3,loc='upper center',frameon=False)
    output(fig,'九例联合误差')
def lossplot(indices):
    flights=[(old(k),sim(k,'startW'))for k in indices]
    t=np.arange(0,1201,3)
    fig,axes=plt.subplots(2,1,figsize=(9.1,5.9),sharex=True)
    fig.subplots_adjust(hspace=.16)
    for i,ax in enumerate(axes):
        j=(5,3)[i]
        v=np.array([[0]+[(y[j]-x[j])/(1000 if j==5 else 1) for x,y in zip(a['steps'],b['steps'],strict=True)]for a,b in flights])
        mu=v.mean(axis=0);q1,q3=np.quantile(v,[.25,.75],axis=0)
        ax.axhline(0,c='#8496A7',lw=1,zorder=1)
        ax.fill_between(t,q1,q3,color=pale,alpha=.85,lw=0,label='第 25 至 75 百分位')
        ax.plot(t,mu,c=navy,lw=2.2,label='21 例配对均值')
        for x in [400,800]:ax.axvline(x,c=grey,lw=.95,ls='--')
        for x in [600,1200]:
            y=mu[x//3]
            ax.scatter(x,y,s=32,fc=cyan,ec='white',zorder=3,clip_on=False)
            ax.annotate(f'{y:+.1f}',(x,y),xytext=((0 if x==600 else -12),9 if i==0 or x==1200 else -18),
                 textcoords='offset points',ha='center',color='#006D67',weight='bold')
        ax.set(ylabel=('航程差 / km','速度差 / (m/s)')[i],xlim=(0,1200),xticks=np.arange(0,1201,200))
        ax.margins(y=.2)
    axes[-1].set_xlabel('时间 / s',labelpad=6)
    axes[0].legend(loc='upper left',frameon=False,fontsize=10)
    output(fig,'开局降阻后丢失的21例')
if __name__=='__main__':
    pairs(load(OUT/'explain.json')['hard'])
    lossplot(load(OUT/'review.json')['methods']['startW']['lost_seeds'])