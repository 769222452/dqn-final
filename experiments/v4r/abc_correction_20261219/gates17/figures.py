"""Publication exports. Panel denominators, axes and units are explicit."""
from .audit import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.lines import Line2D
ink='#173E60';blue='#46759B';teal='#117E7D';gold='#AC512E';pale='#DFE8EE';text='#253F54'
fp=Path(os.environ.get('GATES17_FONT','C:/Windows/Fonts/msyh.ttc'))
font_manager.fontManager.addfont(str(fp))
mpl.rcParams.update({'font.family':font_manager.FontProperties(fname=str(fp)).get_name(),'axes.unicode_minus':False,
 'font.size':10,'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':'#B7C6D0','axes.labelcolor':text,'text.color':text,'xtick.color':text,'ytick.color':text,
 'xtick.major.size':3,'ytick.major.size':0,'axes.titlelocation':'left','axes.titlepad':12,'axes.titlesize':11,'axes.titleweight':'bold','axes.titlecolor':ink})
def save_fig(fig,name):
    for suffix in ('png','pdf','svg'):
        path=R/(name+'.'+suffix)
        if not path.exists():fig.savefig(path,dpi=196,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
def columns(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def diagnostic():
    q=read('static_levels_summary.csv')
    t=columns(old.ROOT/'review/windows.csv')
    selected=[r for r in t if r['start']=='0']
    data=[r for r in read('forecast_by_time.csv')if r['panel']=='dev']
    fig,(a,b)=plt.subplots(1,2,figsize=(11,3.7),layout='constrained',gridspec_kw={'wspace':.06})
    for ax in (a,b):
        ax.grid(axis='y',color=pale,zorder=0);ax.set_axisbelow(True)
    a.set_title('A   选形规则改变后的构型变化率')
    a.set_ylabel('变化率 / %');a.set_xlabel('请求档位');a.set_ylim(0,113)
    xx=range(len(q));a.set_xticks(xx,[r['w']for r in q])
    a.bar(xx,[float(r['changed_pct'])for r in q],width=.61,color=[ink,teal,blue,blue,blue,blue])
    for i,row in enumerate(q):
        v=float(row['changed_pct']);a.text(i,v+2,f'{v:.1f}',ha='center',fontsize=9)
    b.set_title('B   零档规则在起飞时启用，改变持续时间')
    dur=[0]+[int(x['duration'])for x in selected];hits=[96]+[int(x['hits'])for x in selected]
    b.plot(dur,hits,'o-',lw=2,ms=6,color=teal)
    b.set_xlabel('持续时间 / s');b.set_ylabel('训练组命中数 / 120');b.set_ylim(90,120)
    b.set_xticks(dur);b.set_xlim(-54,1260)
    for i,(x,y)in enumerate(zip(dur,hits)):b.text(x,y+1.4,str(y),ha='center',color=ink)
    save_fig(fig,'选形与干预时长')
    fig,(a,b)=plt.subplots(1,2,figsize=(11,3.7),layout='constrained',gridspec_kw={'wspace':.06})
    ts=[int(x['t'])for x in data]
    for ax in (a,b):
        ax.grid(axis='y',color=pale,zorder=0);ax.set_axisbelow(True);ax.set_xlabel('决策时刻 / s')
        ax.set_xticks([0,192,384,576,768,960,1152]);ax.set_xlim(0,1152);ax.set_ylim(bottom=0)
    a.set_title('A   两方案仍有相同飞行历史的案例数')
    a.set_ylabel('案例数 / 120')
    a.step(ts,[int(r['common'])for r in data],where='post',lw=2,color=ink,label='相同飞行历史')
    a.step(ts,[int(r['only_on'])for r in data],where='post',lw=2,color=teal,label='其中仅启用时命中')
    a.legend(frameon=False);a.set_ylim(0,126)
    b.set_title('B   不同决策时刻的终端航程预测误差')
    b.set_ylabel('平均绝对误差 / km')
    for name,key,color in [('未启用','off',ink),('全程启用','on',teal)]:
        b.plot(ts,[float(r[key+'_MAE_D'])for r in data],'-o',ms=3,lw=1.6,color=color,label=name)
    b.axhline(5,lw=1,ls='--',color=gold,label='命中容差')
    b.legend(frameon=False)
    save_fig(fig,'旧开发集预测误差')
def results():
    q=read('comparisons.csv')
    by={(r['panel'],r['role']):r for r in q}
    labels={'zero':'仅零档全程启用','w2':'另改 0.2 档','w4':'另改 0.4 档','w6':'另改 0.6 档','all':'六档一起改','legacy':'原时长选择','long':'并列选长窗口','seven':'7 次可逆决策','dense':'25 次可逆决策','guard':'条件调整初始升力'}
    fig,(a,b)=plt.subplots(1,2,figsize=(11,5.15),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
    names=list(labels)
    y=np.arange(len(names))[::-1]
    a.set_title('A   新复核组命中数');a.set_yticks(y,labels.values())
    b.set_title('B   相对各自对照的命中变化');b.set_yticks(y,['' if m=='zero'else '对原时长' if m=='long'else '对 7 次' if m=='dense'else '对仅零档' for m in names],fontsize=8.5)
    ref={'zero':'','dense':'对 7 次','long':'对原时长'}
    for ax in (a,b):
        ax.set_axisbelow(True);ax.grid(axis='x',color=pale)
        ax.set_ylim(-.75,len(names)-.25)
        for h in (4.5,2.5,.5):ax.axhline(h,color=pale,lw=.9)
    rr=[by['fresh',k]for k in names]
    x=[int(i['hits'])for i in rr];lo=min(x)-3
    a.set_xlabel('命中数 / 120');a.set_xlim(lo,123);a.set_xticks(np.arange((lo+1)//2*2,121,2))
    a.axvline(x[0],ls='--',color=blue,lw=1)
    largest=max(int(i[c])for i in rr for c in ('lost','improved'))
    b.set_xlim(-largest-3,largest+3);b.axvline(0,color=ink,lw=1.2)
    b.set_xlabel('案例数')
    jump=max(1,(largest+1)//4);b.set_xticks(np.arange(-(largest//jump)*jump,largest+1,jump))
    for j,(r,n,hit)in enumerate(zip(rr,y,x)):
        a.scatter(hit,n,color=ink if j==0 else blue,s=46,zorder=5)
        a.annotate(str(hit),(hit,n),xytext=(6,0),textcoords='offset points',ha='left',va='center',fontsize=9)
        if j==0:
            b.text(0,n,'零档基准',ha='center',va='center',backgroundcolor='white',fontsize=9);continue
        left,right=-int(r['lost']),int(r['improved'])
        for point,col,align in [(left,gold,'right'),(right,teal,'left')]:
            b.barh(n,point,height=.54,color=col)
            if point:b.text(point+(.32 if point>0 else -.32),n,f'{point:+}',va='center',ha=align,color=col,fontsize=9)
        if not left and not right:b.text(0,n,'0',va='center',ha='center',backgroundcolor='white')
    save_fig(fig,'新复核组配对结果')
if __name__=='__main__':
    if 'diagnostic'in sys.argv:diagnostic()
    else:results()
