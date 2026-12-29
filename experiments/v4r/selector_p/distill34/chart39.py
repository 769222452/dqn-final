"""Fit-set diagnostics. A colored block is one task, not an action or a time step."""
from figures34 import *
import compare34 as cp
from matplotlib.patches import Rectangle

def show_fit():
    source=cp.sample('historical',raw=False)
    s=[x for x in source if x['cause']=='short']
    h=sorted(s,key=lambda x:(not x['T']['hit'],-x['I']['d']))
    root=D/'reports/historical_base'
    raw=readt(root/'crossfit.csv')
    def policy(method):
        rr=[r for r in raw if r['method']==method]
        if method=='rule':rr=readt(D/'reports/rule_historical/pairs.csv')
        assert len(rr)==len({r['seed'] for r in rr})==len(source)
        return {r['seed']:int(r['J'])for r in rr}
    cases=[('原学生',{r['seed']:r['I']['hit']for r in source},BLUE),
           ('全程教师',{r['seed']:r['T']['hit']for r in source},TEAL),
           ('816 秒联合修正',policy('constant_trim'),BLUE),
           ('按阈值选择',policy('rule'),BLUE),
           ('学习等待价值',policy('delayed'),TEAL),
           ('保守回报选择',policy('retain'),TEAL)]
    best={r['seed']:int(r['possible'])for r in readt(root/'measured_options.csv')}
    assert len(source)==148 and len(h)==31 and sum(x['T']['hit']for x in h)==4
    assert sum(best[x['seed']]for x in h)==14
    assert sum(not r['I']['hit'] for r in source)==43
    f=plt.figure(figsize=(12.5,5.75))
    f.text(.025,.945,'原学生航程不足的 31 例，哪些能补回来？',weight='bold',fontsize=19)
    f.text(.025,.878,'训练诊断    /    每列代表同一个任务，实色为命中。右侧两列分别统计航程不足组和全部案例。',color=GREY,fontsize=11.5)
    ax=f.add_axes([.025,.218,.95,.61])
    ax.set(xlim=(-7.2,41.4),ylim=(-.55,7.65))
    ax.axis('off')
    for j,(lo,hi,l)in enumerate(((0,4,'教师成功'),(4,31,'师生均失败的 27 例'))):
        ax.text(.5*(lo+hi),7.28,l,fontsize=10.3,ha='center',va='center',color=NAVY,weight='bold')
        ax.plot([lo+.08,hi-.08],[6.91]*2,color=(TEAL if not j else GREY),lw=1.6)
    for x,a in [(33.4,'不足组'),(38.8,'全体')]:
        ax.text(x,7.28,a,weight='bold',fontsize=11,ha='center',va='center')
        ax.plot([x-2.,x+2.],[6.91]*2,color=GREY,lw=1.)
    for n,(name,b,c)in enumerate(cases+[('已试方案至少一个成功',best,'#99825C')]):
        y=6.4-n-(.34 if n==6 else 0)
        ax.text(-.42,y,name,fontsize=10 if n==6 else 11,ha='right',va='center',color=(NAVY if n!=6 else '#826438'))
        for i,x in enumerate(h):
            ax.add_patch(Rectangle((i+.065,y-.335),.87,.67,facecolor=c if b[x['seed']] else '#E8EFF2',lw=0))
        if n==6:ax.plot([-7.1,41.1],[y+.68]*2,color=LIGHT,lw=.9)
        a=sum(b[x['seed']]for x in h)
        ax.text(33.4,y,f'{a} / 31',fontsize=11,ha='center',va='center',weight='bold',color=c)
        ax.text(38.8,y,f'{sum(b.values())} / 148',fontsize=11,ha='center',va='center',color=c)
    ax.plot([4,4],[-.32,6.82],lw=.8,color=NAVY)
    f.text(.028,.132,'两种选择方法都命中 126 例，其中 125 例相同。学习等待价值与阈值规则各多救回 1 个不同的航程不足任务。',fontsize=11.6,weight='bold')
    f.text(.028,.065,'学习选择器按目标格留出，辅助预测模型共用。末行按任务事后汇总，不能作为单个策略的成绩。未命中也不能据此判定物理不可达。',fontsize=10.4,color=GREY)
    emit(f,'paired_shortfall39')

if __name__=='__main__':show_fit()
