"""Paired terminal errors from the frozen primary sample. No axes cropped across groups."""
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from figures34 import D, read, readt, check, sha, plt, np, NAVY, GREY, LIGHT, TEAL, RUST, emit

HERE = D/'reports'/'phase70'
BANDS = [('low','低末速','1300 ≤ V < 1400'),('middle','中末速','1400 ≤ V < 1500'),
         ('high','高末速','1500 ≤ V < 1600')]


def chart():
    receipt = read(HERE/'receipt.json')
    check(all(sha((HERE/k).read_bytes())==v for k,v in receipt['files'].items()),'changed source')
    data=[a for a in readt(HERE/'cases.csv') if a['group']=='confirm']
    count={x['band']:x for x in readt(HERE/'summary.csv') if x['group']=='confirm'}
    fig, axes = plt.subplots(1,3,figsize=(13.9,5.45),sharex=True,sharey=True)
    fig.subplots_adjust(left=.070,right=.99,bottom=.222,top=.730,wspace=.073)
    fig.text(.016,.966,'航程短缺超过 10 km 的任务，修正后离目标还有多远？',
             fontsize=18,fontweight='bold',va='top')
    fig.text(.017,.893,'主确认集  ·  按原学生的航程误差筛出 '+str(len(data))+' 例，按目标末速分组。每条线连接同一任务的两个终点。',
             fontsize=11,color=GREY,va='top')
    for ax,(key,name,band) in zip(axes,BANDS):
        s = [v for v in data if v['band']==key]
        n = len(s)
        a,b,c,d,y = np.array([[float(r[f])for r in s]for f in ('I_d','I_v','J_d','J_v','J_hit')])
        check(((abs(c)<=5)&(abs(d)<=25)==y).all() and (a< -10).all(),'threshold')
        check(n==int(count[key]['n'])and int(y.sum())==int(count[key]['recovered']),'size')
        check(min(a.min(),c.min())> -105 and max(a.max(),c.max())<20 and min(b.min(),d.min())> -170 and
              max(b.max(),d.max())<50, 'plot extent')
        ax.axvline(0,color=LIGHT,linewidth=.9,zorder=0)
        ax.axhline(0,color=LIGHT,linewidth=.9,zorder=0)
        ax.add_patch(Rectangle((-5,-25),10,50,color='#C4E7DD',zorder=0))
        for u,v,w,x in zip(a,b,c,d):
            ax.plot((u,w),(v,x),color='#A6BAC6',alpha=.58,linewidth=.95,zorder=1)
        ax.scatter(a,b,s=23,facecolor='white',edgecolors=GREY,linewidth=.9,zorder=2)
        miss=y==0
        ax.scatter(c[miss],d[miss],s=20,color=RUST,zorder=3,alpha=.84)
        ax.scatter(c[~miss],d[~miss],s=32,marker='D',facecolor=TEAL,edgecolors='white',linewidth=.5,zorder=4)
        ax.set(xlim=(-105,20),ylim=(-170,50),xticks=[-100,-75,-50,-25,0],yticks=[-150,-100,-50,0,50])
        ax.set_title(name+'     '+str(int(y.sum()))+' / '+str(n)+' 命中',fontsize=13,pad=11)
        ax.text(.015,.945,band+' m/s',ha='left',va='top',transform=ax.transAxes,fontsize=10,color=GREY)
        ax.tick_params(labelsize=10,length=3)
        ax.grid(axis='y',color=LIGHT,linewidth=.5)
    axes[0].set_ylabel('末速误差 (m/s)',labelpad=5)
    axes[1].set_xlabel('航程误差 (km)     ·     实际值减目标值',labelpad=6)
    items=[Line2D([],[],ls='',marker='o',mfc='white',mec=GREY,label='原学生'),
           Line2D([],[],ls='',marker='o',color=RUST,label='新学生未命中'),
           Line2D([],[],ls='',marker='D',color=TEAL,label='新学生命中'),
           Patch(color='#C4E7DD',label='联合容差区 (±5 km，±25 m/s)')]
    fig.legend(handles=items,ncol=4,loc='lower center',bbox_to_anchor=(.52,.001),
               handlelength=1.25,handletextpad=.52,columnspacing=2.35,frameon=False)
    return fig


if __name__=='__main__': emit(chart(),'severe_shortfall')
