"""Plot the fixed cohort and the evidence available before the extra 144 s study."""
from figures34 import *
from matplotlib.patches import Rectangle


def survey():
    report=D/'reports'
    cov=report/'cover44_fresh_fit'
    paths=[cov/'shortfalls.csv', report/'phase_fresh_fit/coverage.csv',
           report/'check_hold460/fresh_fit.csv',cov/'cases.csv']
    short,segment,policy,cases=[readt(p)for p in paths]
    missed={r['seed'] for r in short if r['depth']=='gt10' and not int(r['joint'])}
    seen={r['seed']:r for r in short}
    by_seed={r['seed']:r for r in cases}
    fn={r['seed']:int(r['J']) for r in policy}
    require=set(by_seed)
    check(len(missed)==47 and len(seen)==len(short)==83 and len(segment)==len(require)==408
          and require==set(fn)=={r['seed']for r in segment},'figure cohorts')
    check(all(int(r['found'])==int(seen[r['seed']]['joint']) for r in cases if r['seed']in seen),'old arms')
    def earlier(r):
        return float(r['required'])<=.7 and float(r['surplus'])<=60.
    def extra(r):
        return float(r['required'])<=.7 and float(r['surplus'])>60.
    check(sum(earlier(r)for r in segment)==46 and sum(extra(r)for r in segment)==75 and
          sum(extra(r) and r['seed']in missed for r in segment)==37,'window sizes')
    cohorts=[]
    for group,key in [('5–10 km','5to10'),('超过 10 km','gt10')]:
        sel=[q for q in short if q['depth']==key]
        cohorts.append((group,len(sel),[sum(int(q['teacher_hit']) for q in sel),sum(fn[q['seed']] for q in sel),
                                        sum(int(q['joint']) for q in sel)]))
    check(cohorts[0][1:]==(30,[4,16,18]) and cohorts[1][1:]==(53,[1,4,6]),'control observations')
    f,(a,b)=plt.subplots(1,2,figsize=(13.1,5.55),gridspec_kw={'width_ratios':[1.18,1.]})
    f.subplots_adjust(top=.768,bottom=.26,left=.066,right=.97,wspace=.26)
    f.text(.014,.943,'航程不足的任务中，哪些没有测过第一阶段修正？',weight='bold',fontsize=17)
    f.text(.016,.878,'第三批拟合任务  ·  408 例     /     仅统计补测前的证据     /     所有分组都保留原分母',fontsize=10.7,color=GREY)
    a.set_title('A     144 秒时的原学生观测',fontsize=12,pad=12)
    a.set(xlim=(-130,185),ylim=(.49,1.027))
    for x0,x1,col in ((-130,60,'#E2EFF6'),(60,185,'#F9ECDD')):
        a.add_patch(Rectangle((x0,.49),x1-x0,.21,facecolor=col,edgecolor='none'))
    a.axhline(.7,color=GREY,lw=.9,ls=(0,(4,3)))
    a.plot([60,60],[.49,.7],ls=(0,(4,3)),color=GREY,lw=.9)
    a.set_xticks([-100,-50,0,60,100,150])
    a.set_yticks([.5,.6,.7,.8,.9,1.])
    a.tick_params(labelsize=9,length=3)
    a.set_ylabel('所需平均减速度  /  (m/s²)',fontsize=10)
    a.set_xlabel('估算剩余航程裕量  /  km',fontsize=10,labelpad=6)
    for out in (False,True):
        q=[v for v in segment if (v['seed']in missed)==out]
        a.scatter([float(v['surplus'])for v in q],[float(v['required'])for v in q],
                  color=RUST if out else BLUE,marker='x' if out else 'o',s=25 if out else 12,
                  lw=1.4 if out else 0,alpha=.92 if out else .5,zorder=3)
    a.text(-120,.511,'已测 46 例',weight='bold',fontsize=10,color=BLUE)
    a.text(69,.511,'补测 75 例',weight='bold',fontsize=10,color=RUST)
    b.set_title('B     按原学生航程短缺量统计命中',fontsize=12,pad=12)
    b.set_xlim(0,.77);b.set_ylim(-.79,3.90)
    b.set_xticks([0,.2,.4,.6],['0%','20%','40%','60%'])
    b.set_yticks([])
    b.grid(axis='x',c=LIGHT,lw=.7)
    b.tick_params(labelsize=9,length=3)
    b.spines['left'].set_visible(False)
    for i,(label,n,z) in enumerate(cohorts):
        y=3.29-2.44*i
        b.text(0,y+.22,f'{label}    ·    {n} 例',fontsize=11,weight='bold',va='center')
        for j,((k,c),v) in enumerate(zip([('全程教师',GOLD),('回报选择器',TEAL),('事后择优',GREY)],z)):
            v0=y-.25-j*.5
            b.barh(v0,v/n,color=c,height=.28)
            b.text(v/n+.017,v0,f'{k}   {v}/{n}',va='center',fontsize=9.4)
    f.text(.016,.081,'×',color=RUST,weight='bold',fontsize=13)
    f.text(.034,.082,'标出 47 个航程短缺超过 10 km、已测动作均未命中的任务。其中 37 个落入补测区域。',fontsize=10.25)
    f.text(.016,.022,'回报选择器仅用前两批任务拟合。事后择优表示在已测动作中找到过成功轨迹，不能当作在线成绩或物理可达上限。',fontsize=10,color=GREY)
    emit(f,'shortfall_before_extension')
    save(report/'survey51.json',dict(sources={p.relative_to(D).as_posix():sha(p.read_bytes())for p in paths},
                                     code=sha(Path(__file__).read_bytes()),summary=cohorts))


if __name__=='__main__':survey()
