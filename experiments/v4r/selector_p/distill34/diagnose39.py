"""Inspect differences at the registered 576 s comparison on all eligible rescue_fit cases."""
from figures34 import *
from learn34 import at
import compare34, coast37, improve37, student34
from collections import Counter

def collect(group):
    root='ramp_'+group
    plan=read(D/'runs'/root/'plan.json')
    parent,base=compare34.source(group)
    data,rr=verified(root,True)
    check(plan['group']==group and plan['reference']==parent and plan['tasks']==improve37.coverage(group),'selection')
    coef=np.asarray(plan['aux']['coast']['coef'])
    records=[];flow=[]
    for x in plan['tasks']:
        s=x['seed'];k=s+'_B'
        q=rr[k];u=unpack(data,k,q['sha'])
        old=unpack(parent,s+'_I',base[s+'_I']['sha'])
        student34.identical(old,u)
        v=u['trials']['catch'];z=q['trials']['catch'];r=base[s+'_T']
        check(all(z[h]==a for h,a in row(v).items()),'endpoint identity')
        o=at(old['decisions'][12])
        d0,v0,_,_=coast37.demands(o.obs,coef)
        gain=z['hit']-q['hit']
        a=('kept' if q['hit'] else 'none') if gain==0 else ('rescued' if gain==1 else 'lost')
        records.append(dict(seed=s,tile=x['tile'],I=q['hit'],T=r['hit'],J=z['hit'],status=a,adv=z['adv'],
            coasting_d=d0,coasting_v=v0,student_d=q['d'],student_v=q['v'],changed_d=z['d'],changed_v=z['v'],
            required=improve37.variables(o.obs)[1],first_change=z['physical_s']))
        if gain==-1:
            for j in range(12,26):
                t=48*j
                diff=dict(seed=s,t=t)
                for key,act in (('I',u),('new',v)):
                    y=act['data'];m=y['steps'][16*j-1]
                    check(m[1]==t,'boundary')
                    diff[key+'_distance_km']=m[5]/1000.
                    diff[key+'_speed']=m[3]
                    diff[key+'_w']=y['execution'][16*j]['requested_w'] if j<25 else None
                diff['delta_D_km']=diff['new_distance_km']-diff['I_distance_km']
                diff['delta_V_mps']=diff['new_speed']-diff['I_speed']
                flow.append(diff)
    check(len(records)==len(rr),'missing record')
    folder=D/'reports'/root
    table(folder/'pair576.csv',records)
    if flow:table(folder/'changes576.csv',flow)
    save(folder/'check576b.json',dict(src=parent,run=data,reader=sha(Path(__file__).read_bytes()),
        counts=dict(Counter(x['status']for x in records)),n=len(rr)))
    return records

def draw(z):
    check(len(z)==138 and sum(x['I'] and not x['T'] for x in z)==0,'figure cohort')
    f=plt.figure(figsize=(12.2,5.6))
    f.text(.018,.982,'576 秒干预能补回哪些任务？',fontsize=19,weight='bold')
    f.text(.018,.915,'定向训练样本中符合条件的 138 例    /    同任务、同扰动，分别运行原学生、教师和干预策略',fontsize=11.5,color=GREY)
    a=f.add_axes([.035,.26,.395,.56])
    a.set_xlim(0,78);a.set_ylim(-.20,3.05);a.axis('off')
    a.text(0,3.00,'原成功情况',fontsize=12,weight='bold')
    a.text(75,3.00,'干预后成功数',fontsize=12,weight='bold',ha='right')
    bins=[('师生共同成功',1,1,BLUE),('仅教师成功',0,1,TEAL),('师生均失败',0,0,GOLD)]
    for i,(txt,b,c,color) in enumerate(bins):
        w=[x for x in z if (x['I'],x['T'])==(b,c)]
        total=len(w);wins=sum(x['J']for x in w);y=2.37-i
        a.text(0,y,txt,va='center',fontsize=12)
        a.text(75,y,f'{wins} / {total}',ha='right',va='center',fontsize=13,weight='bold',color=color)
        a.barh(y-.31,total,height=.19,color=LIGHT)
        a.barh(y-.31,wins,height=.19,color=color)
        if i==0:a.barh(y-.31,total-wins,left=wins,height=.19,color=RUST)
    b=f.add_axes([.53,.235,.443,.585])
    b.spines[['left','bottom']].set_color('#91AAB8')
    b.set_xlim(-68,90);b.set_ylim(-20,60)
    b.axvline(0.,ls='--',lw=1,color=GREY,zorder=2)
    b.grid(lw=.6,color=LIGHT)
    b.set_ylabel('预测航程误差 (km)',fontsize=11)
    b.set_xlabel('576 秒时预测的末速误差 (m/s)',fontsize=11)
    b.set_title('两次失守都出现在预测末速偏高的一侧',fontsize=12,pad=10)
    for i,(key,label,c,marker) in enumerate([('none','仍未成功','#ABBAC3','o'),('kept','保住成功',BLUE,'s'),
            ('rescued','新增成功',TEAL,'o'),('lost','原命中丢失',RUST,'X')]):
        data=[x for x in z if x['status']==key]
        b.scatter([r['coasting_v']for r in data],[r['coasting_d']for r in data],marker=marker,
             color=c,s=112 if key=='lost' else 30,linewidths=.6,edgecolor='white',zorder=3+i,label=f'{label} {len(data)}')
    b.legend(loc='upper left',frameon=False,ncol=1,fontsize=9,handletextpad=.12,labelspacing=.50)
    total=[sum(r[h]for r in z)for h in ('I','T','J')]
    f.text(.035,.197,'原学生     教师      576 秒干预',fontsize=11,color=GREY)
    f.text(.036,.124,f'{total[0]}        {total[1]}          {total[2]}',fontsize=14,weight='bold')
    f.text(.018,.025,'坐标为保持零制动请求时的预测误差，颜色取自完整闭环仿真。此组不含学生独赢任务，不能据此判断独赢保持率或全域提升。',fontsize=10,color=GREY)
    emit(f,'paired_576')
if __name__=='__main__':draw(collect('rescue_fit'))
