"""Plots from sealed counts, with disjoint cohorts kept distinct."""
from bench import *
os.environ['MPLCONFIGDIR']=str(D/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Patch
import datetime
NAVY='#18384D'
BLUE='#3C75A0'
TEAL='#148879'
RUST='#C15C3E'
GOLD='#BF882F'
GREY='#6D8596'
LIGHT='#DEE7EC'
for font in ('msyh.ttc','msyhbd.ttc'):
    f=Path('C:/Windows/Fonts')/font
    if f.exists():fontManager.addfont(str(f))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.spines.right':False,
 'axes.spines.top':False,'axes.edgecolor':LIGHT,'axes.labelcolor':NAVY,'text.color':NAVY,'xtick.color':NAVY,
 'ytick.color':NAVY,'axes.titlelocation':'left','axes.titleweight':'bold','axes.unicode_minus':False,
 'axes.axisbelow':True,'pdf.fonttype':42,'font.size':11,'lines.solid_capstyle':'round'})
def emit(f,name):
    path=D/'figures'
    path.mkdir(exist_ok=True)
    for ext in ('png','pdf'):
        out=io.BytesIO()
        md={'CreationDate':datetime.datetime(2026,12,29,tzinfo=datetime.timezone.utc)} if ext=='pdf' else {}
        f.savefig(out,format=ext,dpi=190,bbox_inches='tight',pad_inches=.20,facecolor='white',metadata=md)
        atom(path/(name+'.'+ext),out.getvalue())
    plt.close(f)
def baseline(k='historical'):
    folder=D/'reports'/k
    stats=read(folder/'totals.json')['stats']
    r=readt(folder/'states.csv')
    q=[v for v in r if int(v['t'])==816]
    assert len(q)==stats['n']==148
    f=plt.figure(figsize=(12,5.8))
    f.text(.02,1.02,'航程不足的信号何时出现？',fontsize=20,weight='bold')
    f.text(.02,.953,'148 个历史诊断任务   /   原学生命中 105 个，教师命中 114 个   /   两者各自独立飞完整程',fontsize=12)
    grid=f.add_gridspec(1,2,left=.08,right=.98,top=.80,bottom=.18,wspace=.25)
    a=f.add_subplot(grid[0])
    q0=[v for v in q if v['cause']=='short']
    clock=[576,720,816,912,1008,1104]
    for col,name,color,style in [('I_coarse_d','原名义航程预测',BLUE,'o'),('I_k','计入目标末速的进度估算',TEAL,'s')]:
        values=[]
        for t in clock:
            u=[v for v in r if v['cause']=='short' and int(v['t'])==t]
            assert len(u)==31
            values.append(sum(float(v[col])<0 for v in u))
        a.plot(clock,values,color=color,lw=2.2,marker=style,ms=6,label=name)
        for t,y in zip(clock,values):
            a.text(t,y+(1.2 if col=='I_k' else -2.8),str(y),ha='center',color=color,fontsize=10,weight='bold')
    a.set_title('A    31 个最终航程不足任务中，被提前标出的数量',pad=15,fontsize=12)
    a.set_xticks(clock)
    a.set_ylim(-4,36)
    a.set_yticks([0,10,20,31])
    a.grid(axis='y',color=LIGHT)
    a.set_xlabel('决策时刻  /  s')
    a.set_ylabel('已标出航程不足的任务数')
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,ncol=2,fontsize=10)
    b=f.add_subplot(grid[1])
    b.axhspan(-5,5,color=TEAL,alpha=.07)
    b.axhline(-5,color=GREY,ls='--',lw=.9)
    b.axhline(5,color=GREY,ls='--',lw=.9)
    b.axvline(0,color=GREY,ls=':',lw=1.1)
    for group,name,c,m in [('hit','原成功',BLUE,'o'),('short','航程不足',RUST,'v'),('excess','航程过长',GOLD,'^')]:
        z=[v for v in q if v['cause']==group]
        b.scatter([float(v['I_k']) for v in z],[float(v['end_d'])for v in z],s=35,c=c,alpha=.85,
                 edgecolor='white',linewidth=.45,marker=m,label=name)
    b.set_title('B    816 s 时，进度估算仍有误报',pad=15,fontsize=12)
    b.set_xlabel('计入目标末速的进度估算  /  km')
    b.set_ylabel('实际终端航程误差  /  km')
    b.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,fontsize=10)
    b.text(.96,.08,'估算为负的 44 例中\n25 例最终航程不足\n18 例原本成功，1 例航程过长',ha='right',va='bottom',
           transform=b.transAxes,fontsize=10.5,color=NAVY,linespacing=1.6,bbox=dict(facecolor='white',edgecolor='none',pad=5))
    assert sum(float(v['I_k'])<0 for v in q0)==25 and sum(float(v['I_k'])<0 for v in q)==44
    assert sum(float(v['I_k'])<0 and v['cause']=='hit' for v in q)==18
    emit(f,'shortfall_signal')
if __name__=='__main__':baseline()
