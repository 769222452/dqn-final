"""Display the actual discordant development cases from factor55, with full denominator."""
from figures34 import NAVY, BLUE, TEAL, GREY, LIGHT, RUST, plt, D, read, readt, check, sha, emit
from matplotlib.patches import Rectangle
from collections import defaultdict

ROLES=[('now','立即联合'),('light','延后轻调'),('later','延后联合')]
PAIR={'11':'师生都成功','10':'原学生独赢','01':'教师独赢','00':'师生都失败'}
ROOT=D/'reports'/'factor55_development'


def panel():
    proof=read(ROOT/'manifest.json')
    check(all(sha((ROOT/k).read_bytes())==h for k,h in proof['evidence'].items()),'unsealed factors')
    cases=defaultdict(dict)
    for x in readt(ROOT/'cases.csv'):
        if x['group']!='development':continue
        k=(x['head'],x['timing'])
        check(k not in cases[x['seed']],'duplicate')
        cases[x['seed']][k]=x
    keys=[(a,b)for a in ('h460','h868')for b,_ in ROLES]
    check(len(cases)==272 and all(set(v)==set(keys) for v in cases.values()),'denominator')
    for d in cases.values():
        check(len({x['I']+x['T']for x in d.values()})==1,'different anchors')
    diff=sorted(s for s,d in cases.items() if len({x['hit']for x in d.values()})>1)
    check(len(diff)==6,'this graphic describes the sealed six discordances')
    f=plt.figure(figsize=(10.4,5.87))
    ax=f.add_axes([.02,.126,.963,.72])
    ax.axis('off');ax.set_xlim(0,9.65);ax.set_ylim(-1.05,7.98)
    f.text(.019,.951,'总命中数相同，保住的任务却有变化',fontsize=17,weight='bold')
    f.text(.019,.887,'开发集 272 例中，266 例在六种设置下成败一致。下表列出其余 6 例。',fontsize=11.3,color=GREY)
    for x,lab in [(0,'任务编号'),(1.44,'原始结果')]:
        ax.text(x,6.52,lab,ha='left',va='center',fontsize=10.5,color=GREY)
    for block,label in enumerate(['用 460 个任务拟合','用 868 个任务拟合']):
        x=3.0+3.36*block
        ax.text(x+1.575,7.46,label,va='center',ha='center',weight='bold',fontsize=12,color=BLUE)
        ax.plot([x,x+3.15],[7.045,7.045],color=LIGHT,lw=1)
        for col,(_,lab) in enumerate(ROLES):
            ax.text(x+.525+1.05*col,6.52,lab,ha='center',va='center',fontsize=10.35)
    for i,s in enumerate(diff):
        y=5.52-i
        d=cases[s];k=d[keys[0]]
        ax.text(0,y,s,fontsize=10.6,va='center')
        ax.text(1.44,y,PAIR[k['I']+k['T']],fontsize=10.6,va='center')
        for j,key in enumerate(keys):
            x=3.0+3.36*(j//3)+1.05*(j%3)
            hit=d[key]['hit']=='1'
            ax.add_patch(Rectangle((x+.018,y-.457),1.014,.914,facecolor='#D6EEE8'if hit else '#F8E8DE',edgecolor='none'))
            ax.text(x+.525,y,'命中'if hit else '未中',color='#106858'if hit else '#A04129',ha='center',va='center',fontsize=10.75)
    ax.text(0,-.592,'全部 272 例命中数',fontsize=11.3,va='center',weight='bold')
    for col,key in enumerate(keys):
        x=3.0+3.36*(col//3)+1.05*(col%3)
        ax.text(x+.525,-.592,str(sum(int(v[key]['hit']) for v in cases.values())),va='center',ha='center',weight='bold',fontsize=12.5)
    f.text(.019,.038,'延后指等待一个 48 秒决策周期。两批拟合任务的分布也有变化，不能将差异单独归因于样本数量。',fontsize=10,color=GREY)
    emit(f,'timing_effects60')


if __name__=='__main__':panel()
