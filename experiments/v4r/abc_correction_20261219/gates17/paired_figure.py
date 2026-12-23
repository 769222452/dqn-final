"""Show individual changes and the distribution of the added switch cost."""
from .figures import *
from matplotlib.patches import Rectangle
def draw():
    rows=read('confirm_cases.csv')
    d={m:{int(x['k']):x for x in rows if x['arm']==m}for m in ('zero','route')}
    a,b=d['zero'],d['route']
    check(len(a)==len(b)==240 and list(a)==list(b),'pairs')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.5,4.2),layout='constrained',gridspec_kw={'wspace':.06})
    for u in ax,bx:
        u.set_axisbelow(True);u.grid(color=pale,lw=.8)
    ax.set_title('A   改变命中判定的 3 对案例')
    ax.add_patch(Rectangle((-5,-25),10,50,facecolor='#E1F0F0',edgecolor=teal,lw=1.1,zorder=1,ls='--'))
    ax.set_xlim(-6.7,6.8);ax.set_ylim(-32,35);ax.set_xticks([-5,-2.5,0,2.5,5]);ax.set_yticks([-25,-12.5,0,12.5,25])
    ax.set_xlabel('航程误差 / km');ax.set_ylabel('末速误差 / (m/s)')
    for k in a:
        if a[k]['hit']==b[k]['hit']:continue
        col=teal if b[k]['hit']=='1'else gold
        v,w=[(float(x[k]['dd']),float(x[k]['dv']))for x in (a,b)]
        ax.annotate('',xy=w,xytext=v,arrowprops=dict(arrowstyle='->',color=col,lw=1.6,shrinkA=4,shrinkB=5))
        ax.scatter(*v,s=46,edgecolors=col,facecolors='white',linewidths=1.5,zorder=3)
        ax.scatter(*w,s=46,c=col,zorder=4)
        ax.annotate(f'{k%1000:03d}',v,xytext=(6,3),textcoords='offset points',fontsize=10,color=col)
    ax.legend(handles=[Line2D([],[],color=ink,marker='o',mfc='white',ls='none',label='仅改零档'),
                        Line2D([],[],color=ink,marker='o',ls='none',label='组合规则')],loc='upper left',frameon=False,fontsize=9)
    bx.set_title('B   全部 240 对案例的构型切换次数')
    def data(x):return np.array([int(y['switches'])for y in x.values()])
    v,w=data(a),data(b);up=max(v.max(),w.max())+2
    pts,n=np.unique(np.stack([v,w],1),axis=0,return_counts=True)
    bx.plot([0,up],[0,up],ls='--',lw=1.1,color=blue)
    bx.scatter(*pts.T,s=13+10*n,facecolors=blue,edgecolors='none',alpha=.63)
    bx.scatter(v.mean(),w.mean(),marker='D',s=60,c=gold,edgecolors='white',linewidths=1,zorder=5,label='配对均值')
    bx.set_xlim(0,up);bx.set_ylim(0,up)
    bx.set_xlabel('仅改零档 / 次');bx.set_ylabel('组合规则 / 次')
    bx.legend(frameon=False,loc='lower right')
    print('more less equal',sum(w>v),sum(w<v),sum(w==v),int(sum(w-v)))
    save_fig(fig,'独立配对与切换代价')
if __name__=='__main__':draw()
