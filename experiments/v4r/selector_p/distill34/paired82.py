"""Grid-paired comparisons for two independent sets of tasks. No paired-disturbance claim."""
from style82 import *
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from collections import Counter
A,B=(M[k+'_hit'] for k in KEYS)
def difference():
    f=canvas(184,144)
    a=axes(f,15.,72.2,66.5,63.4)
    z=mesh(a,B-A,limits=(-70,70),cmap=diff)
    tag(a,'(a)  网格命中率差值')
    colorbar(f,z,83.9,72.2,63.4,'变构 − 固定 / 百分点',[-70,-35,0,35,70],2.65)
    a=axes(f,116.2,72.2,63.4,63.4)
    cnt=Counter(zip(A.ravel(),B.ravel()))
    x,y=np.array(list(cnt)).T
    w=np.array(list(cnt.values()))
    a.plot([0,100],[0,100],lw=.7,color='#333840',ls=(0,(5,3)),zorder=1)
    for z,col,m,lab in ((y>x,c0,'o','变构较高'),(y<x,c1,'v','固定较高'),(y==x,'#737e84','s','两者相同')):
        a.scatter(x[z],y[z],marker=m,s=7.+5.*np.log2(w[z]),alpha=.80,facecolors=col,linewidths=.18,
                  edgecolors='white',label=lab,zorder=2)
    a.set(xlim=(-6,106),ylim=(-6,106),xticks=np.arange(0,101,20),yticks=np.arange(0,101,20))
    a.tick_params(which='both',right=True,top=True);a.set_xlabel('固定构型命中率 / %');a.set_ylabel('变构命中率 / %')
    tag(a,'(b)  同一网格的命中率')
    a.legend(loc='lower right',handletextpad=.22,handlelength=1.15,borderaxespad=.3,prop=ZH)
    for i,d in enumerate(('D','V')):
        a=axes(f,15.+88*i,12.2,72.7,40.)
        frame(a,d)
        delta=(B-A).mean(axis=i)
        se=np.sqrt((A*(100-A)/99.+B*(100-B)/99.).sum(axis=i))/A.shape[i]
        x=(XD,YV)[i]
        a.fill_between(x,delta-1.96*se,delta+1.96*se,color='#4189a5',alpha=.22,lw=0)
        a.plot(x,delta,color=c0,lw=1.12,marker='o',mew=.75,ms=3.2,mfc='white')
        a.set_ylim(-2,30);a.set_yticks([0,5,10,15,20,25,30])
        a.set_ylabel('命中率差值 / 百分点')
        a.axhline(0,ls=(0,(4,3)),color='#64696b',lw=.5)
        tag(a,('(c)  按航程分组','(d)  按末速分组')[i])
    dump(f,'图2_网格配对与命中率差值')
def coverage():
    f=canvas(184,149)
    colors=('#f8f9f8','#5abbad','#de855b','#203e6f')
    cm=ListedColormap(colors)
    for i,t in enumerate((50,90)):
        a=axes(f,15.+87.4*i,71.6,72.3,62.)
        ca,cb=A>=t,B>=t
        check((~ca|cb).all(),'hidden fixed-only cell')
        mesh(a,ca.astype(int)*2+cb.astype(int),limits=(-.5,3.5),cmap=cm)
        tag(a,('(a)  命中率 ≥ 50%','(b)  命中率 ≥ 90%')[i])
        a=axes(f,15.+87.4*i,12.2,72.3,40.)
        for j,U in enumerate((ca,cb)):
            w=U.sum(axis=0)*25.
            col=(c0,c1)[j]
            a.stairs(w,ED,baseline=None,color=col,lw=1.15,linestyle=('-','--')[j],label=names[j])
            a.plot(XD,w,ls='none',marker=('o','^')[j],mfc=('white',col)[j],mec=col,mew=.7,ms=3.2)
        frame(a,'D');a.set_ylim(-16,418);a.set_yticks([0,100,200,300,400])
        a.yaxis.set_minor_locator(MultipleLocator(50))
        a.set_ylabel('达标末速总宽度 / (m/s)')
        tag(a,('(c)  50% 阈值','(d)  90% 阈值')[i])
        if not i:
            a.legend(prop=ZH,handles=[Line2D([],[],marker=('o','^')[k],mfc=('white',c1)[k],mec=(c0,c1)[k],mew=.7,
                lw=1.12,color=(c0,c1)[k],markersize=3.2,ls=('-','--')[k],label=names[k])for k in (0,1)],
                loc='upper center',ncol=2,bbox_to_anchor=(.5,1.028),columnspacing=1.6,handletextpad=.6)
    f.legend(prop=ZH,handles=[Patch(facecolor=colors[i],edgecolor='#9eabb2'if i==0 else 'none',lw=.44,label=k)
             for i,k in ((3,'共同达标'),(1,'仅变构达标'),(0,'均未达标'))],
             loc='upper center',bbox_to_anchor=(.516,1.002),ncol=3,columnspacing=2.5,handlelength=1.7,handletextpad=.6)
    dump(f,'图3_共同达标区与变构新增区')
def curve():
    f=canvas(184,78.)
    z=1.959963984540054
    threshold=np.arange(1,101)
    for i in (0,1):
        a=axes(f,15.+86*i,12,73.6,57.9)
        for j,mat in enumerate((A,B)):
            p=mat/100.
            lower=(p+z*z/200.-z*np.sqrt(p*(1.-p)/100.+z*z/40000.))/(1.+z*z/100.)
            count=np.array([np.sum((100*lower if i else mat)>=t)for t in threshold])
            a.plot(threshold,count,marker=('o','^')[j],markevery=(4,5),color=(c0,c1)[j],
                mfc='white'if j==0 else c1,ms=3.45,mew=.75,lw=1.14,ls=('-','--')[j],label=names[j])
        a.tick_params(which='both',top=True,right=True)
        a.set_ylim(-5,460);a.set_yticks([0,100,200,300,400])
        a.set_xlim(0,102);a.set_xticks([0,20,40,60,80,100])
        a.yaxis.set_minor_locator(MultipleLocator(50));a.xaxis.set_minor_locator(MultipleLocator(10))
        a.set_xlabel('命中率阈值 / %');a.set_ylabel('达标网格数')
        tag(a,('(a)  按实测命中率','(b)  按 95% 置信区间下限')[i])
        a.legend(loc='upper right',borderaxespad=.4,prop=ZH)
    dump(f,'图4_覆盖范围与抽样不确定性')
if __name__=='__main__':
    difference();coverage();curve()
