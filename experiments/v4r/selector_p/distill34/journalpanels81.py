"""Paired contrasts and endpoint diagnostics. Every probability uses all assigned tasks."""
from journal81 import *
from journaldata81 import table,check
def diff_rate(axis):
    win=M['pair_01']/100.;loss=M['pair_10']/100.
    delta=win-loss
    # A paired difference takes values +1/0/-1. Use its second moment to
    # account for within-case correlation, then average independent strata.
    var=(win+loss-delta**2)/99.
    se=np.sqrt(np.maximum(var,0.).sum(axis=axis))/var.shape[axis]
    return delta.mean(axis=axis)*100.,se*100.
def paired():
    f=canvas(184,154)
    for i,title in enumerate(('(a)  仅变构命中','(b)  仅固定构型命中')):
        a=axes(f,15.1+82*i,83.5,67.5,63.4)
        z=mesh(a,M['pair_'+('01','10')[i]],limits=(0,70))
        tag(a,title)
    colorbar(f,z,167.4,83.5,63.4,'任务占比 / %',list(range(0,71,10)))
    a=axes(f,15.1,12.4,67.5,54.6)
    d=M['pair_01']-M['pair_10']
    z=mesh(a,d,limits=(-70,70),cmap=diff)
    tag(a,'(c)  命中率差值（变构 − 固定）')
    colorbar(f,z,85.,12.4,54.6,'差值 / 百分点',[-70,-35,0,35,70],2.6)
    a=axes(f,115.6,12.4,64.,54.6)
    frame(a,'D')
    h,e=diff_rate(0)
    a.set_ylim(-7.5,22.5);a.set_yticks([-5,0,5,10,15,20])
    a.axhline(0,color='#4d5259',lw=.65,ls=(0,(4,2)))
    a.fill_between(XD,h-1.96*e,h+1.96*e,color='#4a91a9',alpha=.26,lw=0)
    a.plot(XD,h,color='#184779',lw=1.16,marker='o',ms=3.1,mec='#184779',mew=.7,mfc='white')
    a.set_ylabel('命中率差值 / 百分点');tag(a,'(d)  按航程分组的配对差值')
    dump(f,'图3_相同任务配对差值')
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
    dump(f,'图4_终端误差方向')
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
    f.legend(hh,ll,loc='upper center',bbox_to_anchor=(.516,1.0),ncol=5,
                handlelength=1.55,columnspacing=1.6,handletextpad=.5,borderaxespad=.22)
    dump(f,'图5_命中与未命中分类')
def compare():
    f=canvas(184,149.5)
    for i,(key,title) in enumerate(zip(KEYS,T)):
        a=axes(f,15.1+82*(i%2),86.3-73.9*(i//2),67.5,55.2)
        z=mesh(a,M[key+'_hit'],overlay=True)
        tag(a,'('+chr(97+i)+')  '+title)
    colorbar(f,z,167.2,86.3,55.2,hlab)
    a=axes(f,97.1,12.4,67.5,55.2)
    for i,key in enumerate(KEYS):
        p=np.arange(1,101)
        n=np.array([(M[key+'_hit']>=q).sum()for q in p])
        a.plot(p,n,label=T[i],color=(c0,c1,c2)[i],linestyle=('-','--','-.')[i],lw=1.1,
            marker=('o','^','s')[i],markevery=(9,10),ms=3.1,mew=.75,mfc='white')
    a.tick_params(which='both',top=True,right=True)
    a.set_xlabel('命中率阈值 / %');a.set_ylabel('达标网格数')
    a.set_ylim(0,505);a.set_yticks([0,100,200,300,400,500]);a.set_xlim(0,101)
    a.xaxis.set_minor_locator(MultipleLocator(10))
    a.legend(loc='upper right',ncol=1,handlelength=2.2,borderaxespad=.3,labelspacing=.24,handletextpad=.4)
    tag(a,'(d)  命中率与覆盖范围')
    dump(f,'图6_三组策略的任务覆盖')
def table81():
    rows=[]
    for j,mode in enumerate(('range_km','speed_mps')):
        edge=(ED,EV)[j]
        d,e=diff_rate(j)
        for i,(l,r) in enumerate(zip(edge[:-1],edge[1:])):
            m=dict(group=mode,lo=l,hi=r,n=N[j]*100)
            for key in KEYS:
                t=M[key+'_hit']/100.
                mean=t.mean(axis=j)[i]
                se=np.sqrt((t*(1.-t)/99.).sum(axis=j))[i]/t.shape[j]
                m[key+'_pct']=round(100*mean,6);m[key+'_se_pp']=round(100*se,6)
            rows.append(dict(**m,paired_gain_pp=round(d[i],6),paired_se_pp=round(e[i],6)))
    table(PAPER/'profiles51.csv',rows)
if __name__=='__main__':
    paired();matrix();endpoint();compare();table81()
