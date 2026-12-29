"""Match observed first-phase responses with the *original* student during training.
Examples were selected for prior failures; do not interpret as an evaluation rate.
"""
from figures34 import *
import argparse, timeprofile39 as ts, phase39, population, student34
from matplotlib.lines import Line2D
CASES=('58122250','58130166')
CONTROLS=('pressure_alone','reduce_alone')
CUTS=(0,144,288,384,432,576,816,1008,1200)

def extract(group):
    check(group in population.LEARN,'no development or confirmation data')
    name='phase_'+group
    uid,records=verified(name,True)
    check(digest(phase39.design(group))==uid,'early action identity')
    rows=[];measure=[];paths={}
    for key,item in sorted(records.items()):
        u=unpack(uid,key,item['sha'])
        b=row(u)
        seed=item['seed']
        check(key==seed+'_B' and set(u['trials'])==set(phase39.ARMS),'early coverage')
        for a,v in u['trials'].items():
            e=row(v);diff=student34.first_change(u,v)
            check(all(item['trials'][a][k]==q for k,q in {**diff,**e}.items()),'receipt drift')
            info=dict(seed=seed,tile=item['tile'],option=a)
            rows.append(dict(**info,**diff,I=b['hit'],J=e['hit'],d0=b['d'],d1=e['d'],v0=b['v'],v1=e['v'],
                         switches0=b['switch'],switches1=e['switch'],margin0=b['margin'],margin1=e['margin']))
            for start,end in zip(CUTS,CUTS[1:]):
                q,r=[ts.segment(p['data'],start,end) for p in (u,v)]
                ok=q is not None and r is not None
                x=dict(**info,begin=start,end=end,available=int(ok))
                for k in ts.FIELDS:
                    x['base_'+k]=q[k] if q else None
                    x['option_'+k]=r[k] if r else None
                    x['change_'+k]=r[k]-q[k] if ok else None
                measure.append(x)
            if seed in CASES and a in CONTROLS:
                steps=u['data']['steps'];altered=v['data']['steps']
                check(len(steps)==len(altered)==400 and all(i[1]==j[1] for i,j in zip(steps,altered)),'missing endpoints')
                times=np.asarray([0.]+[i[1]for i in steps])
                d=np.asarray([0.]+[(j[5]-i[5])/1000. for i,j in zip(steps,altered)])
                s=np.asarray([0.]+[j[3]-i[3]for i,j in zip(steps,altered)])
                check(abs(d[-1]-(e['d']-b['d']))<1e-8 and abs(s[-1]-(e['v']-b['v']))<1e-8,'endpoint mismatch')
                paths[seed,a]=(times,d,s,b,e)
    out=D/'reports'/name
    table(out/'first44.csv',rows)
    table(out/'intervals44.csv',measure)
    save(out/'first44.json',dict(uid=uid,n=len(records),actions=len(rows),script=sha(Path(__file__).read_bytes()),
                              metric=sha((D/'timeprofile39.py').read_bytes())))
    return paths

def draw(paths):
    f,axes=plt.subplots(2,2,figsize=(12.2,6.05),sharex=True,sharey='row')
    f.subplots_adjust(left=.08,right=.976,top=.735,bottom=.186,wspace=.124,hspace=.28)
    f.text(.016,.93,'相似的航程短缺，两种不同的恢复方式',weight='bold',fontsize=17)
    f.text(.016,.863,'同一任务与扰动下，曲线表示相对原学生的实际仿真差值。两项干预分开执行。',color=GREY)
    labels=('只提高动压比请求','只降低变构请求')
    f.legend([Line2D([],[],color=c,lw=2.6)for c in (TEAL,BLUE)],labels,
            loc='upper right',bbox_to_anchor=(.984,.993),ncol=2,frameon=False,fontsize=11)
    for col,seed in enumerate(CASES):
        b=paths[seed,CONTROLS[0]][3]
        good=paths[seed,CONTROLS[col]][4]
        check(not b['hit']and good['hit']and not paths[seed,CONTROLS[1-col]][4]['hit'],'example support')
        ax=axes[0,col]
        ax.set_title(f"案例 {seed}     航程误差  {b['d']:.2f} → {good['d']:.2f} km",fontsize=11.5,pad=12)
        for j,unit in enumerate(('相对航程差 / km','相对速度差 / (m/s)')):
            ax=axes[j,col]
            if not col:ax.set_ylabel(unit)
            ax.set_xlim(0,1200)
            ax.set_xticks([0,144,288,432,624,816,1008,1200])
            ax.grid(axis='y',color=LIGHT,lw=.7)
            ax.tick_params(axis='both',labelsize=9,length=0,pad=6)
            ax.axvline(144,color=TEAL,ls='--',alpha=.5,lw=.9)
            ax.axvline(288,color=BLUE,ls='--',alpha=.5,lw=.9)
            ax.axhline(0,color=GREY,lw=.7)
            for a,c in zip(CONTROLS,(TEAL,BLUE)):
                t,d,v,b,e=paths[seed,a];val=(d,v)[j]
                ax.plot(t,val,color=c,lw=2.1)
                ax.scatter([1200],[val[-1]],s=29,color=c,edgecolor='white',lw=.8,zorder=5,clip_on=False)
            if j:ax.set_xlabel('时间 / s',fontsize=10)
    f.text(.016,.014,'虚线标出最早允许修改的时刻。两个案例均来自训练中的教师独赢任务，不能据此推算整组命中率。',fontsize=10,color=GREY)
    emit(f,'early_recovery')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('groups',nargs='+',choices=population.LEARN)
    for group in ap.parse_args().groups:
        paths=extract(group)
        if group=='rescue_fit':draw(paths)
