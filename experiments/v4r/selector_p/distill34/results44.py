"""Independent frozen comparisons and old membership in separate figures."""
from figures34 import *
import account39,compare34 as cp
from matplotlib.ticker import PercentFormatter

ROLES=(('I','原学生',BLUE),('T','全程教师',GOLD),('J','新学生',TEAL))

def checked(g):
    z,path,totals,identity=account39.audit('confirm',g,False)
    report=read(path/'ledger44.json')
    check(report['identity']==identity and report['cohort']==g and report['policy']=='confirm','identity')
    check(report['totals']['n']==len(z),'unequal denominators')
    for k,v in report['reports'].items():check(sha((path/k).read_bytes())==v,'ledger '+k)
    return z,totals

def panel(ax):
    ax.set_xlim(0,1.26)
    ax.set_xticks(np.linspace(0,1,5))
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.spines[['left','bottom']].set_visible(False)
    ax.grid(axis='x',color=LIGHT,linewidth=.8,zorder=-1)
    ax.tick_params(length=0,pad=7,labelsize=10)
    ax.tick_params(axis='x',colors=GREY)

def bar(ax,y,k,n,c):
    check(0<=k<=n,'count')
    ax.barh(y,1,height=.35,color='#EBF0F4',edgecolor='none')
    if n:ax.barh(y,k/n,height=.35,color=c,edgecolor='none')
    ax.text(1.025,y,(f'{k} / {n}' if n else '无此类任务'),ha='left',va='center',fontsize=10,
            fontweight='bold',color=c if n else GREY)

def rates(ax,z,totals,title):
    panel(ax)
    ax.set_title(title,fontsize=13,pad=12)
    ax.set_ylim(-.9,2.58)
    ax.set_yticks([2,1,0],[s for _,s,_ in ROLES])
    for y,(m,_,c) in zip([2,1,0],ROLES):
        k=sum(q[m]['hit']for q in z)
        bar(ax,y,k,len(z),c)
        p=k/len(z)
        ax.text(p-.022 if p>.19 else p+.02,y,f'{100*p:.1f}%',va='center',
                ha='right' if p>.19 else 'left',color='white' if p>.19 else NAVY,
                fontsize=10,fontweight='bold')
    cmp=totals['comparisons']['J-T']
    lo,hi=cmp['paired_ci']
    ax.text(0,-.305,f"新学生相对教师  {100*cmp['rate_difference']:+.2f} 个百分点"
        + f"    95% 区间 [{100*lo:+.2f}, {100*hi:+.2f}]",transform=ax.transAxes,fontsize=10.5)

def splits(ax,z):
    panel(ax)
    ax.set_title('新学生在各类任务中的命中数',fontsize=12,pad=10)
    ax.set_ylim(-.58,3.55)
    ax.set_yticks([3,2,1,0],['双方成功','仅原学生成功','仅教师成功','双方失败'])
    for y,k,c in zip([3,2,1,0],['11','10','01','00'],[NAVY,BLUE,GOLD,TEAL]):
        a=[x for x in z if x['pair']==k]
        bar(ax,y,sum(x['J']['hit']for x in a),len(a),c)

def comparison(data):
    f,axes=plt.subplots(2,2,figsize=(13.9,7.3))
    f.subplots_adjust(left=.109,right=.986,top=.845,bottom=.139,wspace=.315,hspace=.78)
    f.text(.018,.95,'同一目标、同一扰动下的三种策略',fontsize=18,weight='bold')
    f.text(.985,.949,'新学生独立运行  /  同一套冻结参数',ha='right',color=GREY,fontsize=11)
    for j,(z,totals) in enumerate(data):
        rates(axes[0,j],z,totals,('全域独立确认' if j==0 else '长航程、低末速专项')+
             f'    {len(cp.by(z,"tile"))} 格  ·  {len(z):,} 例')
        splits(axes[1,j],z)
    f.text(.018,.019,'下排按原学生与教师的成败分组。每行分母分别计算。两项评估独立报告，区间按格内配对任务重采样。',fontsize=10.5,color=GREY)
    return f

def legacy(rows):
    groups=[('10','reflown','历史学生独赢','复测'),
            ('01','reflown','历史教师独赢','未参与本次拟合'),
            ('01','fitted_full','历史教师独赢','参与本次拟合')]
    f,axes=plt.subplots(1,3,figsize=(13.5,3.85))
    f.subplots_adjust(left=.035,right=.983,top=.65,bottom=.25,wspace=.14)
    f.text(.019,.912,'原来的独赢任务，在当前 P 下还能完成多少？',fontsize=17,weight='bold')
    for ax,(pair,status,name,note) in zip(axes,groups):
        r=next(t for t in rows if t['original']==pair and t['status']==status)
        n=int(r['n'])
        panel(ax)
        ax.set_ylim(-.8,2.72)
        ax.set_yticks([])
        ax.set_xlim(0,1.39)
        ax.set_title(f'{name}  ·  {note}',fontsize=12,pad=13)
        for y,(m,desc,c) in zip([2,1,0],ROLES):
            bar(ax,y,int(r['current_'+m]),n,c)
            ax.text(0,y+.255,desc,fontsize=10,va='bottom',color=c)
    f.text(.019,.034,'任务按历史成败筛选，三种策略均从起点重飞。右侧任务已用于拟合。该图只说明历史任务的保留情况。',fontsize=10.5,color=GREY)
    return f

def run():
    data=[checked(g) for g in ('confirm','focus_confirm')]
    check([len(a) for a,b in data]==[1088,336],'denominators')
    emit(comparison(data),'frozen_comparison')
    d=D/'reports/win_sets39_full'
    rows=readt(d/'counts.csv')
    check(read(d/'identity.json')['full_flights'] and
          {(q['original'],q['status'],q['n'])for q in rows if q['status']!='all'}==
          {('10','reflown','463'),('01','reflown','364'),('01','fitted_full','166')},'legacy denominators')
    emit(legacy(rows),'historical_contrasts')

if __name__=='__main__':run()
