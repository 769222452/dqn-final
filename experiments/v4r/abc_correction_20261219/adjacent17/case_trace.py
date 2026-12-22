"""A matched trace for the single observed recovery, chosen after evaluation for explanation."""
from .advantage import frozen
from .rollout import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def run():
    k=45314027
    audit=read(OUT/'dev_result.json')
    check(audit['recovered']==[k] and not audit['lost'] and audit['frozen']==frozen()[0],"unrecognized result")
    a=next(z for j,z in archive(15,True) if j==k)
    record=unpack(OUT/'dev_policy'/f"{k}.json.gz")
    b=record['flight']
    e=record['event']
    check(record['frozen']==audit['frozen'] and e['t']==96 and e["decision"]["apply"],'case drift')
    series=[]
    for item in (a,b):
        validate(item,CASES[k])
        check(len(item['steps'])==400 and abs(item['steps'][-1][5]/1000-item['row']['range_km'])<1e-8
              and abs(item['steps'][-1][3]-item['row']['V_end'])<1e-8,'trace mismatch')
    for x,y,u,v in zip(a['steps'],b['steps'],a['execution'],b['execution'],strict=True):
        check(x[0]==y[0]==u['t']==v['t'] and x[1]==y[1],'clocks')
        series.append(dict(t=x[1],D_base_km=x[5]/1000,D_new_km=y[5]/1000,
                     V_base=x[3],V_new=y[3],dh=y[2]-x[2],delta_V=y[3]-x[3],delta_D=(y[5]-x[5])/1000,
                     cl_base=u['certified_cl'],cl_new=v['certified_cl'],
                     w_base=u['requested_w'],w_new=v['requested_w'],
                     geometry_base=u['target'],geometry_new=v['target']))
    table('case_027.csv',series)
    t=np.array([0]+[x['t'] for x in series])
    date=lambda col:np.array([0.]+[x[col] for x in series])
    changed=lambda col:[s['t']-3 for s in series if s[col+'_base']!=s[col+'_new']]
    summary=dict(policy=record['frozen'],k=k,cl_changed=len(changed('cl')),first_CL=changed('cl')[0],
        geometry_changed=len(changed('geometry')),first_geom=changed('geometry')[0],start=e['t'])
    save(OUT/'case_027.json',summary)
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42})
    f,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
    f.subplots_adjust(left=.12,right=.88,bottom=.145,top=.82,hspace=.23)
    for i,(ax,z,lab,color) in enumerate(zip(axes,[date('delta_D'),date('delta_V')],
            ['航程差 / km','速度差 / (m/s)'],['#204E76','#157D79'])):
        ax.axhline(0,lw=.9,color='#9AA9B9',zorder=1)
        ax.axvspan(e['t'],e['t']+12,color='#D17645',alpha=.33,lw=0)
        ax.plot(t,z,color=color,lw=2.1)
        ax.plot(t[-1],z[-1],marker='o',ms=5,color=color,clip_on=False)
        ax.annotate(f'{z[-1]:+.3f}',xy=(1200,z[-1]),xytext=(9,0),textcoords='offset points',
                    ha='left',va='center',fontweight='bold',color=color)
        ax.spines[['right','top']].set_visible(False)
        for where in ['left','bottom']:ax.spines[where].set_color('#B6C5D2')
        ax.tick_params(length=0,pad=6,colors='#34506B')
        ax.grid(axis='y',color='#D9E2EC',lw=.65)
        ax.set_axisbelow(True)
        ax.set_xlim(0,1200)
        ax.set_ylim(z.min()-.16*np.ptp(z),z.max()+.16*np.ptp(z))
        ax.set_ylabel(lab,color=color)
    axes[-1].set_xticks([0,200,400,600,800,1000,1200])
    axes[-1].set_xlabel('时间 / s',color='#34506B')
    f.text(.12,.92,"开发任务 027   |   相邻换档策略相对 v15 的轨迹差",color='#173957',fontsize=15,fontweight='bold')
    f.text(.12,.851,"橙色区间为 96–108 s，阻力请求从 0.4 改为 0.6，此后按原策略闭环飞行",color='#536B82',fontsize=10)
    for ext in ('png','pdf'):f.savefig(OUT/('任务027轨迹差.'+ext),dpi=240)
    f.savefig(OUT/'trace_preview.png',dpi=96)
    print(summary)
if __name__=="__main__":run()
