"""Plot observations only. No simulated interpolation or fitted trend lines."""
from .report import rows,read,OUT,np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot():
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42})
    f,(a,b)=plt.subplots(1,2,figsize=(12.4,4.6),gridspec_kw=dict(width_ratios=[1,1.03]))
    f.subplots_adjust(wspace=.27,top=.75,left=.078,right=.97,bottom=.20)
    dark="#234C73";ok="#198073";red="#B45639";grey="#B4C3D1"
    for ax in [a,b]:
        ax.spines[['right','top']].set_visible(False)
        for where in ['left','bottom']:ax.spines[where].set_color('#B6C5D2')
        ax.tick_params(length=0,pad=6,colors='#34506B')
        ax.grid(axis='y',color='#D9E2EC',lw=.65)
        ax.set_axisbelow(True)
    stats=[x for x in rows('retention.csv') if x['split']=='hold_all'][1:]
    x=np.arange(len(stats)); u=np.array([int(t['correct_to_wrong']) for t in stats]);v=np.array([int(t['wrong_to_correct']) for t in stats])
    for i,hue,label,yy in [(-1,ok,'由不符变为符合',v),(1,red,'由符合变为不符',u)]:
        rect=a.bar(x+i*.18,yy,.32,color=hue,label=label)
        a.bar_label(rect,padding=3,fontsize=10,color=dark)
    a.set_xticks(x,['v15 原拟合','热启动','热启动 + 保留项'])
    a.set_ylim(0,365)
    a.set_ylabel('状态记录数',color=dark)
    a.set_title('相对 v14 的选档一致性变化',loc='left',color='#173957',fontweight='bold',pad=49,fontsize=15)
    a.legend(loc='lower left',bbox_to_anchor=(0.,1.01),ncol=2,frameon=False,borderaxespad=0,handlelength=1.25,fontsize=10)
    data=read(OUT/'effects.json')['phase']
    values=[[data[str(i)][s]for i in range(1,4)]for s in ['positive','zero','negative']]
    mx=max(map(sum,zip(*values)))
    offset=np.zeros(3)
    for yy,hue,label in zip(values,[ok,grey,red],['正优势','零优势','负优势']):
        bars=b.bar(x,yy,.54,color=hue,label=label,bottom=offset)
        for t,z,h in zip(x,offset,yy):
            if h>0:
                if h>mx*.085:b.text(t,z+h*.5,f'{h}',ha='center',va='center',color='white' if hue!=grey else dark,fontsize=11)
                else:b.text(t+.33,z+h*.5,f'{h}',ha='left',va='center',color=hue if hue!=grey else dark,fontsize=10)
        offset+=np.array(yy)
    b.set_xticks(x,['0–400 s','400–800 s','800–1200 s'])
    b.set_xlim(-.57,2.58)
    b.set_ylabel('训练动作对数',color=dark)
    b.set_title('首次换档机会的实际收益',loc='left',color='#173957',fontweight='bold',pad=49,fontsize=15)
    b.legend(loc='lower left',bbox_to_anchor=(0.,1.01),ncol=3,frameon=False,borderaxespad=0,handlelength=1.25,fontsize=10)
    f.text(.268,.035,"与教师对照，仅统计一致性发生变化的记录",ha="center",color="#39536C",fontsize=10)
    f.text(.77,.035,"按触发时刻分组，每个训练场景至多一个动作对",ha="center",color="#39536C",fontsize=10)
    for ext in ('png','pdf'):
        f.savefig(OUT/('修正与优势.'+ext),dpi=240)
    f.savefig(OUT/'preview.png',dpi=96)

if __name__=='__main__':plot()
