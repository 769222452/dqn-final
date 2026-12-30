"""Static slide and paper graphics on a single unsmoothed common scale."""
from maps79 import OUT,read,readt,check,np,STUDIES
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from pathlib import Path

mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'path','font.family':'Arial','axes.unicode_minus':False})
cn=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
cb=FontProperties(fname='C:/Windows/Fonts/msyhbd.ttc')
ink='#112f48';sub='#46637b'
cm=LinearSegmentedColormap.from_list('hit',['#f1f5f8','#d4ebed','#98d1ce','#53b0b0','#287f91','#164f77','#102c53'],256)
stats=read(OUT/'sources.json')
vals=readt(OUT/'grid.csv')
names={'fixed38':'固定构型','morph17':'允许变构','morph03':'允许变构'}
mt=stats['maps']
def at(fig,x,y,txt,sz=14,bold=False,col=ink,align='left',**kw):
    fig.text(x,y,txt,va='center',ha=align,fontproperties=cb if bold else cn,fontsize=sz,color=col,**kw)
def line(fig,x1,y,x2):
    fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,lw=.85,color='#c5d4df'))
def grid(s):
    a=np.array([int(v[s])for v in vals]).reshape(26,25).T
    check(int(a.sum())==mt[s]['hits'] and int((a>=90).sum())==mt[s]['levels']['90'],'plot orientation')
    return a
def panel(ax,s,sz=13):
    a=grid(s)
    im=ax.pcolormesh(np.linspace(2075,2400,27),np.linspace(1175,1800,26),a,
           cmap=cm,vmin=0,vmax=100,edgecolors=(1,1,1,.45),linewidths=.33,antialiased=True)
    ax.set_xlim(2075,2400);ax.set_ylim(1175,1800)
    ax.set_xticks([2075,2150,2200,2250,2300,2350,2400])
    ax.set_yticks([1175,1300,1425,1550,1675,1800])
    ax.tick_params(axis='both',direction='out',pad=5,colors=sub,labelsize=sz,length=3.6)
    ax.set_xlabel('目标航程 / km',fontproperties=cn,color=ink,fontsize=sz+1,labelpad=6)
    ax.set_ylabel('目标末速 / (m/s)',fontproperties=cn,color=ink,fontsize=sz+1,labelpad=8)
    for e in ax.spines.values():e.set_color('#8aa5b7');e.set_linewidth(.75)
    return im
def bar(fig,im,rect,fs=13):
    b=fig.colorbar(im,cax=fig.add_axes(rect),ticks=np.arange(0,101,20))
    b.ax.tick_params(length=3,pad=4,colors=sub,labelsize=fs)
    b.outline.set_linewidth(.65);b.outline.set_edgecolor('#a7bccc')
    b.set_label('网格命中率 / %',fontproperties=cn,color=ink,fontsize=fs+1,labelpad=7)
def ship(fig,k):
    for ext in ('png','svg','pdf'):
        fig.savefig(OUT/(k+'.'+ext),dpi=240,facecolor='white',metadata={'Creator':'V4R flight experiments'})
    fig.savefig(OUT/'preview'/(k+'.png'),dpi=85,facecolor='white')
    plt.close(fig)
def single(s,k):
    fig=plt.figure(figsize=(10.2,8.4))
    v=mt[s]
    at(fig,.117,.944,names[s]+'的区域命中率',21,True)
    at(fig,.853,.944,f"{v['percent']:.2f}%",23,True,'#175774','right')
    at(fig,.117,.890,f"第 {v['round']} 轮冻结策略    ·    L2 扰动    ·    每格 100 例",13.4,False,sub)
    at(fig,.853,.89,f"{v['hits']:,} / 65,000",13.4,False,sub,'right')
    im=panel(fig.add_axes([.117,.143,.736,.694]),s,13)
    bar(fig,im,[.879,.143,.019,.694],12.7)
    ship(fig,k)
def pair(s,k):
    fig=plt.figure(figsize=(16,9))
    old=s=='morph17'
    at(fig,.063,.947,'固定构型与变构策略的区域命中率',23,True)
    at(fig,.955,.947,'跨版本测绘' if old else '同任务配对测绘',15,True,'#166f7c','right')
    line(fig,.063,.898,.956)
    for j,(left,t) in enumerate(zip([.068,.505],['fixed38',s])):
        b=mt[t]
        label=['新版固定构型','旧版变构'][j]if old else names[t]
        at(fig,left,.850,label+f"   R{b['round']:02d}",18,True)
        at(fig,left+.368,.850,f"{b['percent']:.2f}%",20,True,'#175774','right')
        at(fig,left,.799,f"命中 {b['hits']:,} / 65,000",13,False,sub)
        at(fig,left+.368,.799,f"命中率 ≥ 90% 的网格有 {b['levels']['90']} 个",12.6,False,sub,'right')
        im=panel(fig.add_axes([left,.190,.368,.560]),t,12.3)
    bar(fig,im,[.902,.19,.013,.56],12.3)
    line(fig,.063,.083,.956)
    at(fig,.063,.043,'L2 扰动    ·    650 格    ·    每格 100 例    ·    12.5 km × 25 m/s',13,False,sub)
    at(fig,.956,.043,'两批任务独立抽样，版本与训练流程均有差异。'if old else '两组使用相同目标和扰动，变构组净多命中 6,091 例。',13,False,ink,'right')
    ship(fig,k)
def run():
    (OUT/'preview').mkdir(exist_ok=True,parents=True)
    pair('morph17','01_新版固定与旧版变构')
    single('fixed38','02_新版固定_R38')
    single('morph17','03_旧版变构_R17')
    pair('morph03','04_同任务配对_R38与R03')
    single('morph03','05_新版变构_R03')
if __name__=='__main__':run()
