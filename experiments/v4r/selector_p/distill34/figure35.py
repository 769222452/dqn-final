"""Paired outcomes in the pilot. Fixed and learned choices are kept separate."""
from figures34 import *
from matplotlib.lines import Line2D
def study():
    data=readt(D/'reports/qpilot_v2/scores.csv')
    d={z['method']:{k:int(z[k])for k in ('n','I','T','J','gain','loss','Tgain','both_miss_gain','lostS','lostShared','short_gain','choose')} for z in data}
    key=[('constant_ease','减一档'),('constant_brake','加一档'),('constant_guard','912 s 反馈'),
         ('constant_late','1,008 s 反馈'),('constant_delay','先延后制动'),('constant_balance','仅调制动'),
         ('constant_joint','联合调整'),('q1_reward','回报选择 · 第一次'),('q2_reward','回报选择 · 第二次')]
    u=d['constant_joint']
    for a,b in key:
        m=d[a]
        assert (m['n'],m['I'],m['T'])==(148,105,114)
        assert m['gain']+m['I']-m['loss']==m['J'] and m['lostShared']+m['lostS']==m['loss']
        assert m['Tgain']+m['both_miss_gain']==m['gain']
    f=plt.figure(figsize=(11.6,6.2))
    f.text(.015,1.03,'同一批任务中，哪些改动救回了失败，哪些改动丢了原有命中？',fontsize=18,weight='bold')
    f.text(.015,.966,'训练诊断  /  148 个历史案例  ·  保留开局蒸馏  ·  原学生 105 次命中，完整教师 114 次命中',color=GREY,fontsize=11.5)
    ax=f.add_axes([.17,.16,.585,.72])
    ax.spines[:].set_visible(False)
    ax.axvline(0,color=GREY,lw=1.1)
    ax.axhline(6.5,color=LIGHT,lw=1.)
    maxloss=max(d[a]['loss'] for a,b in key);maxgain=max(d[a]['gain']for a,b in key)
    ax.set(xlim=(-max(4,maxloss)-2.75,max(5,maxgain)+2.75),ylim=(8.6,-.6),xticks=[],
           yticks=range(len(key)),yticklabels=[b for a,b in key])
    ax.tick_params(axis='y',length=0,pad=15,labelsize=11.5)
    for i,(a,_) in enumerate(key):
        m=d[a]
        ax.barh(i,m['Tgain'],.54,color=TEAL)
        ax.barh(i,m['both_miss_gain'],.54,left=m['Tgain'],color=BLUE)
        ax.barh(i,-m['lostShared'],.54,color=RUST)
        ax.barh(i,-m['lostS'],.54,left=-m['lostShared'],color=GOLD)
        if m['gain']:ax.text(m['gain']+.35,i,'+'+str(m['gain']),va='center',ha='left',color=TEAL,weight='bold')
        if m['loss']:ax.text(-m['loss']-.35,i,'−'+str(m['loss']),va='center',ha='right',color=RUST,weight='bold')
        y=ax.transData.transform((0,i))[1]
        fy=f.transFigure.inverted().transform((0,y))[1]
        for x,val in ((.80,m['short_gain']),(.91,m['J'])):
            f.text(x,fy,str(val),ha='center',va='center',color=NAVY,fontsize=12,weight='bold' if x>.90 else 'regular')
    for x,title in ((.80,'救回航程不足'),(.91,'总命中数')):
        f.text(x,.896,title,fontsize=11,weight='bold',ha='center')
    f.legend(handles=[Patch(color=c,label=t)for c,t in ((RUST,'损失共同成功'),(GOLD,'损失学生独赢'),(TEAL,'救回教师独赢'),(BLUE,'救回师生双失'))],
             loc='lower left',bbox_to_anchor=(.014,.048),ncol=4,frameon=False,columnspacing=2.4)
    f.text(.019,.009,'上七行对每例采用同一规则，最后两行按完整目标格留出训练选择器。辅助模型共用，结果不代表独立测试。',fontsize=10,color=GREY)
    emit(f,'pilot_gain_loss')
if __name__=='__main__':study()
