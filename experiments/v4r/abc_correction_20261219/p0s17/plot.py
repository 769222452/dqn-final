"""Compact plots of paired endpoint outcomes and conditional training response."""
from .analysis import *
from matplotlib import pyplot as plt, font_manager
import matplotlib as mpl
def export():
    fp=Path(os.environ.get('P0_FONT','C:/Windows/Fonts/msyh.ttc'))
    font_manager.fontManager.addfont(str(fp))
    mpl.rcParams.update({'font.family':font_manager.FontProperties(fname=str(fp)).get_name(),'axes.unicode_minus':False,
        'font.size':11,'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.edgecolor':'#A1AEBB','text.color':'#1E3449','axes.labelcolor':'#1E3449',
        'xtick.color':'#1E3449','ytick.color':'#1E3449'})
    d=ROOT/'review'
    q=load(d/'统计.json')
    fig,axes=plt.subplots(1,2,figsize=(11.3,4.25))
    fig.subplots_adjust(wspace=.5,left=.113,right=.963,bottom=.16,top=.83)
    blue='#225885';teal='#087C79';grey='#8599AB'
    # Score from zero. Annotations include absolute counts so small differences are not overstated.
    for ax,sp in zip(axes,['hold','dev']):
        x=q['panels'][sp]['methods']
        roles=['base','open','feedback','final']
        y=np.arange(4)
        n=x['base']['n'];hits=[x[r]['hit']for r in roles]
        ax.barh(y,[100*k/n for k in hits],height=.51,color=[blue,grey,grey,teal],zorder=2)
        ax.set(xlim=(0,100),ylim=(3.55,-.65),xticks=[0,20,40,60,80,100],yticks=y,yticklabels=[LABEL[r] for r in roles],xlabel='任务命中率 / %')
        ax.tick_params(axis='y',length=0,pad=6)
        ax.set_title(LABEL[sp]+'集',color=blue,pad=10)
        ax.grid(axis='x',lw=.7,color='#DFE6EB',zorder=0)
        for j,k in enumerate(hits):
            ax.text(100*k/n-1.8,j,f'{k}/{n}  ({100*k/n:.1f}%)',ha='right',va='center',color='white',size=10)
        ax.axvline(90,color='#8C5447',lw=1.1,ls=(0,(3,3)),zorder=1)
    for ext in ('png','pdf','svg'):fig.savefig(d/('联合训练与消融.'+ext),bbox_inches='tight',pad_inches=.16,dpi=210)
    plt.close(fig)
    epochs=progress()['epochs']
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.75))
    fig.subplots_adjust(wspace=.33,bottom=.17,left=.09,right=.97)
    for ax,key,lab,col in zip(axes,('hit','mean_G'),('命中数 / 120','平均任务回报'),(blue,teal)):
        y=np.array([r[key]for r in epochs])
        width=max(np.ptp(y),2 if key=='hit'else .02)
        ax.set_ylim(float(y.min()-.35*width),float(y.max()+.45*width))
        ax.plot(range(5),y,'o-',c=col,lw=2.3,ms=7,mec='white',mew=1.2)
        ax.set(xticks=range(5),xlabel='搜索轮次',ylabel=lab,xlim=(-.3,4.3))
        ax.grid(axis='y',color='#DCE6EE',lw=.7)
        if key=='hit':ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        for i,n in enumerate(y):
            ax.annotate(str(n) if key=='hit'else f'{n:.3f}',(i,n),xytext=(0,9),textcoords='offset points',ha='center',color=col)
    for ext in ('png','pdf','svg'):fig.savefig(d/('训练集逐轮变化.'+ext),bbox_inches='tight',dpi=190)
    plt.close(fig)
if __name__=='__main__':export()
