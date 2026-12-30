"""Observed final states and switching activity under the two frozen controllers."""
from style82 import *
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullLocator
from matplotlib.patches import Rectangle
def outcomes():
    f=canvas(184,144)
    r=rows('endpoints')
    e=rows('errors')
    sx=np.unique([float(q['D_lo_km'])for q in r]);vx=np.unique([float(q['V_lo_mps'])for q in r])
    for k,key in enumerate(KEYS):
        a=axes(f,15.+82.1*k,71.6,67.5,64.)
        h=np.array([int(q[key])for q in r]).reshape(len(vx),len(sx))
        check(h.sum()==info[key]['normal_endpoints'],'actual states')
        # Zero-count bins are blank. Both panels share the positive log scale.
        z=a.pcolormesh(np.r_[sx,sx[-1]+12.5],np.r_[vx,vx[-1]+25],np.ma.masked_equal(h,0),
              cmap=density,norm=LogNorm(1,700),edgecolors='face',lw=.08,antialiased=False)
        a.set_yticks([1100,1200,1300,1400,1500,1600,1700])
        a.set_xticks([2000,2100,2200,2300,2400])
        a.set_xlabel('实际航程 / km');a.set_ylabel('实际末速 / (m/s)')
        a.xaxis.set_minor_locator(MultipleLocator(50));a.yaxis.set_minor_locator(MultipleLocator(50))
        a.tick_params(which='both',right=True,top=True)
        tag(a,('(a)  固定构型','(b)  允许变构')[k])
    bar=f.colorbar(z,cax=axes(f,167.6,71.6,2.9,64.),ticks=[1,5,20,100,500],format='%d')
    bar.solids.set_edgecolor('face');bar.solids.set_rasterized(False)
    bar.ax.yaxis.set_minor_locator(NullLocator())
    bar.ax.tick_params(length=2,width=.5,pad=2.8,labelsize=8.4,direction='out')
    bar.outline.set_linewidth(.5);bar.set_label('每格任务数',labelpad=3.2,fontsize=9.4)
    for k,kind in enumerate(('range','speed')):
        a=axes(f,15.+87.*k,12.4,73.5,39.8)
        lim=(5.,25.)[k]
        x=np.array([float(q[('D_tol_km','V_tol_mps')[k]])for q in e])
        a.axvline(lim,color='#555b62',ls=(0,(3.,3.)),lw=.7,zorder=1)
        for j,key in enumerate(KEYS):
            y=100.*np.array([int(q[key+'_'+kind])for q in e])/info[key]['normal_endpoints']
            check(y[-1]==100. and np.all(np.diff(y)>=0),'not cumulative')
            a.plot(x,y,color=(c0,c1)[j],lw=1.15,ls=('-','--')[j],label=names[j],zorder=2)
            i=np.flatnonzero(x==lim)[0]
            a.plot([lim],[y[i]],marker=('o','^')[j],mec=(c0,c1)[j],mfc=('white',c1)[j],mew=.85,ms=3.6,zorder=3)
        a.set_xscale('symlog',linthresh=lim,linscale=.55)
        ticks=([0,5,10,25,50,100,250],[0,25,50,100,250,500])[k]
        a.set_xticks(ticks,[str(x)for x in ticks]);a.set_xlim(0,(310.,700.)[k])
        a.set_ylim(0,105);a.set_yticks([0,20,40,60,80,100]);a.set_ylabel('累计占比 / %')
        a.set_xlabel(('航程绝对误差 / km','末速绝对误差 / (m/s)')[k])
        tag(a,('(c)  航程误差分布','(d)  末速误差分布')[k])
        a.tick_params(which='both',right=True,top=True)
        if not k:a.legend(prop=ZH,loc='lower right',borderaxespad=.33)
    dump(f,'图7_实际飞行终点与误差分布')
def switches():
    f=canvas(184,137)
    a=axes(f,15.2,67.,64.,62.)
    m=M['morph17_n_switch']/100.
    z=mesh(a,m,limits=(0.,35.))
    tag(a,'(a)  平均变构次数')
    colorbar(f,z,81.5,67.,62.,'变构次数',list(range(0,36,5)))
    r=rows('switches')
    whole=np.array([int(x['complete']) for x in r])
    part=np.array([int(x['hits'])for x in r])
    check(whole.sum()==info['morph17']['normal_endpoints'] and part.sum()==info['morph17']['hits'],'accounting')
    a=axes(f,112,67.,65.5,62.)
    centers=np.arange(2,90,5)
    for j,y in enumerate((part,whole-part)):
        h=y.reshape(18,5).sum(axis=1)/y.sum()*100.
        a.bar(centers+(j-.5)*2.08,h,width=1.92,color=(c0,'#d87f46')[j],label=('命中','未命中')[j])
    a.set_xlim(-2.5,87.5);a.set_xticks([0,20,40,60,80]);a.set_xlabel('变构次数')
    a.set_ylabel('组内占比 / %');a.legend(prop=ZH,loc='upper right',handlelength=1.35)
    a.tick_params(top=True,right=True)
    tag(a,'(b)  完整飞行的变构次数分布')
    for k,mode in enumerate(('D','V')):
        a=axes(f,15.2+87*k,12.4,73.,36.)
        x=(XD,YV)[k]
        q=np.quantile(m,[.25,.5,.75],axis=k)
        a.fill_between(x,q[0],q[2],alpha=.23,color='#298995',lw=0)
        a.plot(x,q[1],color='#19516f',lw=1.12,ms=3.1,mew=.75,mfc='white',marker='o')
        a.set_ylim(0,35);a.set_yticks([0,10,20,30]);a.set_ylabel('变构次数')
        frame(a,mode)
        tag(a,('(c)  按航程分组','(d)  按末速分组')[k])
    dump(f,'图8_变构次数与任务分布')
if __name__=='__main__':
    outcomes();switches()
