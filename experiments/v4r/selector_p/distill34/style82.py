"""Chinese typesetting for the fixed R38 / morphing R17 report.
Standalone rendering: place the plotting modules next to the data/数据 folder.
"""
from pathlib import Path
import json, csv, os, hashlib
import numpy as np
PAPER=Path(os.getenv('PAPER82',Path(__file__).resolve().parent))
DATA=PAPER/'数据'
KEYS=('fixed38','morph17')
ED=np.arange(2075.,2400.01,12.5);EV=np.arange(1175.,1800.01,25.)
XD=(ED[1:]+ED[:-1])*.5;YV=(EV[1:]+EV[:-1])*.5
N=(len(YV),len(XD))
def check(u,w):
    if not u:raise ValueError(w)
def rows(name):
    p=DATA/(name+'.csv')
    check(hashlib.sha256(p.read_bytes()).hexdigest()==info['files'][p.name],name)
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
info=json.loads((DATA/'source.json').read_bytes())
def read_data():
    r=rows('grids')
    return {k:np.asarray([float(q[k])for q in r]).reshape(N)for k in r[0]}
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ZH=FontProperties(family='SimSun',size=8.8)
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator,FixedLocator
from matplotlib.collections import LineCollection
from pathlib import Path
import numpy as np
import warnings,sys
warnings.filterwarnings('error',message='Glyph .* missing.*')
M=read_data()
names=('固定构型','允许变构')
T=names
white='#ffffff'
ink='#15191e'
c0,c1,c2='#245087','#bc4d20','#038072'
density=LinearSegmentedColormap.from_list('Sea',[
 (0.,'#f7f9f8'),(.12,'#ddeee7'),(.30,'#a8ddce'),(.5,'#58bdb9'),(.69,'#2a8fa8'),(.86,'#225b8a'),(1.,'#132d59')],N=256)
diff=LinearSegmentedColormap.from_list('Diverge',['#a03a26','#da7545','#f3c9a5','#faf9f5','#addcd7','#409bb0','#143a75'])
xlab='目标航程 / km'
ylab='目标末速 / (m/s)'
hlab='命中率 / %'
xt=[2100,2150,2200,2250,2300,2350,2400]
yt=[1200,1300,1400,1500,1600,1700,1800]
mm=1/25.4
mpl.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9,'axes.labelsize':9.5,
 'axes.edgecolor':ink,'axes.linewidth':.64,'text.color':ink,'xtick.color':ink,
 'ytick.color':ink,'axes.labelcolor':ink,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
 'axes.labelpad':2.5,'xtick.direction':'in','ytick.direction':'in','xtick.major.width':.6,
 'ytick.major.width':.6,'xtick.major.size':2.9,'ytick.major.size':2.9,
 'xtick.minor.width':.48,'ytick.minor.width':.48,'xtick.minor.size':1.6,'ytick.minor.size':1.6,
 'xtick.major.pad':3,'ytick.major.pad':3,'axes.axisbelow':False,
 'legend.frameon':False,'legend.fontsize':8.8,'lines.solid_capstyle':'round','mathtext.fontset':'stix',
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path','svg.hashsalt':'p81-CN',
 'axes.unicode_minus':True,'axes.formatter.useoffset':False,'savefig.facecolor':'white',
 'figure.facecolor':'white','figure.dpi':130})
def canvas(w,h):return plt.figure(figsize=(w*mm,h*mm),layout=None)
def axes(f,x,y,w,h):
    W,H=f.get_size_inches()/mm
    return f.add_axes((x/W,y/H,w/W,h/H))
def dump(f,title):
    if '--proof' in sys.argv:
        path=PAPER/'proof'
        path.mkdir(exist_ok=True)
        f.savefig(path/(title+'.png'),dpi=165)
    else:
        for ext in ('png','pdf','svg'):
            f.savefig(PAPER/(title+'.'+ext),dpi=600,metadata={'Creator':'L2 experiment'}if ext!='png'else None)
    plt.close(f)
    print(title,flush=True)

def frame(a,mode='D',yl=True,xl=True):
    a.tick_params(which='both',top=True,right=True,labelbottom=xl,labelleft=yl)
    if mode in ('map','D'):
        a.set_xlim(ED[[0,-1]]);a.set_xticks(xt);a.xaxis.set_minor_locator(MultipleLocator(25))
        if xl:a.set_xlabel(xlab)
    elif mode=='V':
        a.set_xlim(EV[[0,-1]]);a.set_xticks(yt);a.xaxis.set_minor_locator(MultipleLocator(50))
        if xl:a.set_xlabel(ylab)
    if mode=='map':
        a.set_ylim(EV[[0,-1]]);a.set_yticks(yt);a.yaxis.set_minor_locator(MultipleLocator(50))
        if yl:a.set_ylabel(ylab)
def tag(a,s,center=False):
    a.text(.5 if center else 0.,1.034,s,transform=a.transAxes,fontsize=10,
            ha='center'if center else'left',va='bottom')
def mesh(a,A,yl=True,xl=True,limits=(0.,100.),cmap=density,overlay=False):
    # Extend each vector cell by the same-colour edge to prevent PDF hairlines.
    z=a.pcolormesh(ED,EV,A,shading='flat',edgecolor='face',lw=.11,
          cmap=cmap,norm=Normalize(*limits),antialiased=False,zorder=-1)
    frame(a,'map',yl,xl)
    if overlay:
        for t,col in [(50,'#102334'),(90,'#ffffff')]:
            # Linear contours between cell centres. Constant half-cell extension
            # to the outer edge for directions clipped by the sampled rectangle.
            cs=a.contour(np.r_[ED[0],XD,ED[-1]],np.r_[EV[0],YV,EV[-1]],np.pad(A,1,mode='edge'),
                       levels=[t],colors=[col],linewidths=.7,zorder=1)
            ix=5 if t==50 else 9
            j=np.flatnonzero(A[:,ix]>=t)
            if len(j):
                a.clabel(cs,[t],inline=True,inline_spacing=2,fontsize=8,fmt={t:str(t)+'%'},
                         manual=[(XD[ix],EV[j[-1]+1])],rightside_up=True)
    return z
def colorbar(f,z,x,y,h,label=hlab,ticks=(0,20,40,60,80,100),w=2.85):
    bar=f.colorbar(z,cax=axes(f,x,y,w,h),ticks=ticks)
    bar.solids.set_edgecolor('face')
    bar.solids.set_rasterized(False)
    bar.ax.tick_params(length=2,width=.5,pad=2.8,labelsize=8.4,direction='out')
    bar.outline.set_linewidth(.5)
    bar.set_label(label,labelpad=3.2,fontsize=9.4)
def prof(a,key,ix,dim,series=None):
    Z=M[key+'_hit'] if series is None else series
    x=XD if dim==0 else YV
    y=Z.mean(axis=dim);p=Z/100
    # SE for equal-weighted means over independent strata of n=100.
    se=100.*np.sqrt((p*(1.-p)/99.).sum(axis=dim))/Z.shape[dim]
    k=(c0,c1,c2)[ix];mk=('o','^','s')[ix]
    a.fill_between(x,np.maximum(0,y-1.96*se),np.minimum(100,y+1.96*se),color=k,alpha=.14,lw=0,zorder=1)
    a.plot(x,y,marker=mk,color=k,linewidth=1.08,markersize=3.45 if ix==1 else 3.05,mfc=white if not ix else k,
        mec=k,mew=.77 if not ix else .42,ls=('-','--','-.')[ix],markevery=2,label=names[ix]if ix<2 else T[ix],zorder=2.5)
def panel(h=138):
    f=canvas(181,h)
    return f
def main():
    f=canvas(184,141)
    pair=KEYS
    for n,key in enumerate(pair):
        a=axes(f,15.1+82*n,70.4,67.5,63.4)
        z=mesh(a,M[key+'_hit'],overlay=True)
        tag(a,('(a)  ','(b)  ')[n]+names[n])
    colorbar(f,z,167.4,70.4,63.4)
    for i,dim in enumerate(('D','V')):
        a=axes(f,15.1+82*i,12,67.5,38.7)
        for j,k in enumerate(pair):prof(a,k,j,i)
        frame(a,dim)
        a.set_ylim(0,(65,90)[i])
        a.set_ylabel(hlab)
        a.set_yticks(([0,15,30,45,60],[0,20,40,60,80])[i])
        a.yaxis.set_minor_locator(MultipleLocator((5,10)[i]))
        tag(a,('(c)  按航程分组','(d)  按末速分组')[i])
        if not i:a.legend(prop=ZH,loc='upper center',bbox_to_anchor=(.5,1.01),handlelength=2.45,ncol=2,columnspacing=1.5,handletextpad=.55,borderaxespad=.22)
    dump(f,'图1_新版固定与旧版变构')
def single(ix):
    f=canvas(101,78)
    a=axes(f,15,12.4,65.5,62.4)
    z=mesh(a,M[KEYS[ix]+'_hit'],overlay=True)
    colorbar(f,z,83.2,12.4,62.4)
    dump(f,('单图A_新版固定R38','单图B_旧版变构R17')[ix])
def matrix():
    f=canvas(184,107)
    for r,key in enumerate(KEYS[:2]):
        for i,part in enumerate(('short','long','slow','fast')):
            a=axes(f,15.2+37.8*i,59.2-47.*r,34.7,34.8)
            z=mesh(a,M[key+'_'+part],yl=i==0,xl=r==1)
            if i==0:tag(a,('(a)  固定构型','(b)  允许变构')[r])
            if r==0:
                a.text(.5,1.226,('航程偏短','航程偏长','末速偏低','末速偏高')[i],
                     ha='center',va='bottom',transform=a.transAxes,fontsize=10)
            a.set_xticks([2125,2225,2325]);a.xaxis.set_minor_locator(MultipleLocator(50))
            a.set_yticks([1200,1400,1600,1800]);a.yaxis.set_minor_locator(MultipleLocator(100))
            a.set_xlabel('')
    f.text(.485,.019,xlab,ha='center',va='bottom',fontsize=9.5)
    colorbar(f,z,166.3,12.2,81.8,'任务占比 / %')
    dump(f,'图5_终端误差方向')
def endpoint():
    # Each event is classified after flight. The four failure categories and
    # hit category are mutually exclusive and exhaustive.
    f=canvas(184,149)
    for i,(key,tx) in enumerate(zip(KEYS[:2],names)):
        for j in range(2):
            a=axes(f,14.8+89*i,81.-68*j,73.8,50.)
            frame(a,'D' if j==0 else 'V',yl=True)
            tag(a,'('+chr(97+i+2*j)+')  '+tx)
            xx=XD if not j else YV
            y=np.stack([M[key+'_'+t].mean(j)for t in ('hit','Donly','Vonly','both','aborted')])
            check(np.allclose(y.sum(0),100),'bars')
            a.set_ylim(0,100);a.set_yticks([0,20,40,60,80,100])
            a.set_ylabel('任务占比 / %')
            b=0.
            for jx,(z,label,col)in enumerate(zip(y,('命中','仅航程超差','仅末速超差','两项均超差','未完成'),
                    ('#225884','#4ca8ae','#efb759','#dee5e9','#992b39'))):
                a.bar(xx,z,width=(12.5,25)[j]*.94,bottom=b,color=col,edgecolor='none',label=label,zorder=1.5)
                b=b+z
    hh,ll=a.get_legend_handles_labels()
    f.legend(hh,ll,prop=ZH,loc='upper center',bbox_to_anchor=(.516,1.0),ncol=5,
                handlelength=1.55,columnspacing=1.6,handletextpad=.5,borderaxespad=.22)
    dump(f,'图6_命中与未命中分类')
def horizontal():
    f=canvas(184,84)
    for i,key in enumerate(KEYS[:2]):
        a=axes(f,15.1+82*i,12.8,67.5,63.4)
        z=mesh(a,M[key+'_hit'],overlay=True)
        tag(a,('(a)  固定构型','(b)  允许变构')[i])
    colorbar(f,z,167.4,12.8,63.4)
    dump(f,'双图_固定与变构')
if __name__=='__main__':
    main();matrix();endpoint();horizontal();single(0);single(1)
